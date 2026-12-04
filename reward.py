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

def shaped_reward(completions, answer, **kwargs):
    # 1.0 correct; valid-but-wrong gets 0.1 plus up to 0.3 for relative closeness,
    # so hard groups where every sample is wrong still have reward variance.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a in zip(texts, answer):
        p, a = parse_answer(t), int(a)
        if p == a: out.append(1.0)
        elif p == INVALID: out.append(0.0)
        else: out.append(0.1 + 0.3 * max(0.0, 1 - abs(p - a) / max(1, abs(a))))
    return out

REWARDS = {'basic': arithmetic_reward, 'shaped': shaped_reward}

PROMPTS = {
    'basic': 'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42',
    'steps': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132',
    'split': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 34 * 27 - 15:\n34 * 20 = 680\n34 * 7 = 238\n680 + 238 = 918\n918 - 15 = 903\nFINAL: 903',
}

def messages(expression, prompt='basic'):
    return [{'role':'user','content':PROMPTS[prompt].format(expression=expression)}]

if __name__=='__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7','FINAL: 7\nFINAL: 8','FINAL: 7.0','FINAL: 7\nextra',''):
        assert parse_answer(text)==INVALID
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7])==[1.0,0.1,0.0]
    s = shaped_reward(['FINAL: 100','FINAL: 90','FINAL: 300','x'],[100]*4)
    assert s[0]==1.0 and abs(s[1]-0.37)<1e-9 and s[2]==0.1 and s[3]==0.0, s
    assert messages('1 + 2')[0]['content'].startswith('Calculate 1 + 2.') and messages('1 + 2','steps')[0]['content'].startswith('Compute 1 + 2.')
    print('Parser and reward tests passed.')
