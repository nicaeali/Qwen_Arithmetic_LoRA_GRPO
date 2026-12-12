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
    print('Parser and reward tests passed.')
