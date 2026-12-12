"""Shared answer parser and GRPO reward; no GPU dependencies."""
import re
INVALID = -999999

def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def arithmetic_reward(completions, answer, **kwargs):
    # Conversational TRL datasets yield list-of-message completions.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    return [1.0 if parse_answer(t) == int(a) else
            0.1 if parse_answer(t) != INVALID else 0.0
            for t,a in zip(texts,answer)]

# --- Added: progress reward (training only; correctness still decided by parse_answer) ---
WORK_LINE = re.compile(r'(?im)^(?!\s*final).*\d\s*=\s*[+-]?\d')   # an intermediate "x = y" line
LAST_INT = re.compile(r'[+-]?\d+')

def progress_reward(completions, answer, **kwargs):
    # Valid format: 1.0 correct / 0.1 wrong, +0.3 if it shows an intermediate "x = y" line.
    # Invalid format but shows working and its last integer equals the label: 0.5. Else 0.0.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a in zip(texts, answer):
        p, a, work = parse_answer(t), int(a), bool(WORK_LINE.search(t))
        if p != INVALID:
            out.append((1.0 if p == a else 0.1) + (0.3 if work else 0.0))
        else:
            ints = LAST_INT.findall(t)
            out.append(0.5 if work and ints and int(ints[-1]) == a else 0.0)
    return out

# --- Added for 09: verified reward (training only). Same as progress_reward, but the +0.3 working credit
# is given only if every working step is arithmetically correct (checked by a small safe evaluator, no eval()).
import ast
_LATEX = [(r'\times', '*'), (r'\cdot', '*'), (r'\div', '/'), ('×', '*'), ('·', '*'), ('÷', '/'), ('−', '-'), ('–', '-'),
          (r'\left', ''), (r'\right', ''), (r'\(', ' '), (r'\)', ' '), (r'\[', ' '), (r'\]', ' '), (r'\,', ''), ('$', ' '), ('{', ''), ('}', '')]
_MATH_RUN = re.compile(r'[\d\s+\-*/()=.]*\d[\d\s+\-*/()=.]*')   # maximal runs of digits, operators, parens, '=', spaces

def _normalize(line):
    for a, b in _LATEX: line = line.replace(a, b)
    line = re.sub(r'(?<=\d),(?=\d{3}\b)', '', line)            # 2,496 -> 2496
    line = re.sub(r'^\s*(?:\d+[.)]|[-*•])\s+', '', line)        # list markers: '1. ', '2) ', '- '
    return re.sub(r'(?<=\d)\s*[xX]\s*(?=\d)', '*', line)       # 27 x 7 -> 27*7

def _eval_int(expr):
    # Integer-only evaluator for + - * / and parentheses. Returns None if not a valid integer expression.
    try: node = ast.parse(expr.strip(), mode='eval').body
    except (SyntaxError, ValueError): return None
    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) is int: return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand); return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            x, y = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return x + y
            if isinstance(n.op, ast.Sub): return x - y
            if isinstance(n.op, ast.Mult): return x * y
            if y == 0 or x % y: raise ValueError   # integers only: exact division
            return x // y
        raise ValueError
    try:
        v = ev(node); return v if abs(v) < 10**12 else None
    except (ValueError, RecursionError): return None

def check_steps(text):
    # Returns (n_correct, n_bad). A step is a chain "e1 = e2 (= e3 ...)" with an operator somewhere;
    # it is correct only if every side evaluates to the same integer. Wrong or unparseable steps are bad.
    good = bad = 0; prev_last = None
    for raw in text.splitlines():
        if re.match(r'\s*final\s*:', raw, re.I): continue
        line = _normalize(raw)
        for run in _MATH_RUN.findall(line):
            run = run.strip().rstrip('.').strip()
            if '=' not in run: continue
            if run.startswith('=') and prev_last is not None: run = prev_last + ' ' + run   # continuation line "= 2467"
            parts = [p.strip() for p in run.split('=')]
            if len(parts) < 2 or any(not p for p in parts) or not any(re.search(r'\d\s*[-+*/]\s*\(?\s*\d', p) for p in parts):
                if not all(p and re.fullmatch(r'[+-]?\d+', p) for p in parts): bad += 1   # "x = x" restatements are ignored
                continue
            vals = [_eval_int(p) for p in parts]
            if None in vals or len(set(vals)) != 1: bad += 1
            else: good += 1; prev_last = parts[-1]
    return good, bad

def verified_reward(completions, answer, **kwargs):
    # Identical to progress_reward except the +0.3: given only if >=1 working step and all steps check out.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a in zip(texts, answer):
        p, a, work = parse_answer(t), int(a), bool(WORK_LINE.search(t))
        if p != INVALID:
            good, bad = check_steps(t)
            out.append((1.0 if p == a else 0.1) + (0.3 if good and not bad else 0.0))
        else:
            ints = LAST_INT.findall(t)
            out.append(0.5 if work and ints and int(ints[-1]) == a else 0.0)
    return out

DECOMPOSE = ' Multiply two-digit numbers in parts (tens and ones), then add the parts.'

# def messages(expression):
#     return [{'role':'user','content':f'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'}]
def messages(expression, decompose=False):
    extra = DECOMPOSE if decompose else ''
    return [{'role':'user','content':f'Calculate {expression}. Use standard order of operations. Show brief working if helpful.{extra} End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'}]

if __name__=='__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7','FINAL: 7\nFINAL: 8','FINAL: 7.0','FINAL: 7\nextra',''):
        assert parse_answer(text)==INVALID
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7])==[1.0,0.1,0.0]
    assert progress_reward(['7 * 8 = 56\n13 + 56 = 69\nFINAL: 69','FINAL: 69','13 + 56 = 69\n\\boxed{69}','13 + 56 = 70\nFINAL: 70','FINAL: 70','69'],[69]*6)==[1.3,1.0,0.5,0.4,0.1,0.0]
    # 09 verified reward tests
    assert check_steps(r'39 \times 64 = 2576') == (0, 1)
    assert check_steps(r'39 \times 64 = 2496') == (1, 0)
    assert check_steps('2496 - 29 = 2467') == (1, 0)
    assert check_steps('1. 66 * 78 = 5148\n- 5148 - 26 = 5122') == (2, 0)
    assert check_steps('Step 1: 66 * 78 = 5148. Then 5148 - 26 = 5122.') == (2, 0)
    assert check_steps('66 * 78 - 26 = 5148 - 26 = 5122') == (1, 0)
    assert verified_reward(['7 * 8 = 56\n13 + 56 = 69\nFINAL: 69','FINAL: 69','13 + 56 = 69\n\\boxed{69}','13 + 56 = 70\nFINAL: 70','FINAL: 70','69'],[69]*6)==[1.3,1.0,0.5,0.1,0.1,0.0]
    assert verified_reward([r'\( 39 \times 64 = 2496 \)'+'\n'+r'\[ 2496 - 29 = 2467 \]'+'\nFINAL: 2467',
                            '39 × 64 − 29 = 2496 − 29 = 2467\nFINAL: 2467',
                            '39 * 64 = 2576\n2576 - 29 = 2467\nFINAL: 2467',
                            '39 \\cdot 64 = 2496.\nThen 2496 - 29\n= 2467\nFINAL: 2467',
                            '2467 = 2467\nFINAL: 2467',
                            'Multiply 39 by 64 = 2496\nFINAL: 2467'],[2467]*6)==[1.3,1.3,1.0,1.3,1.0,1.0]
    assert verified_reward(['27 x 7 = 189\nFINAL: 189', r'\[ 378 \div 2 = 189 \]'+'\nFINAL: 189', '(75 - 23) * 7 = 52 * 7 = 364\nFINAL: 189', '7 / 2 = 3\nFINAL: 189'],[189]*4)==[1.3,1.3,1.3,1.0]
    print('Parser and reward tests passed.')
