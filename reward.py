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

TWO_DIGIT = r'(\d+) \* (\d)([1-9]) - (\d+)'  # A * BC - D with a nonzero ones digit

def split_score(text, m):
    # Fraction of the four split-multiplication lines present. String checks only: each line must
    # reuse the operands and the model's own earlier results; no arithmetic is computed here.
    A, tens, ones, D = m.groups()
    w = [x.strip() for x in text.strip().splitlines() if x.strip()][:-1]
    def result(i, lhs):
        mm = re.fullmatch(re.escape(lhs) + r' = (\d+)', w[i]) if lhs and i < len(w) else None
        return mm.group(1) if mm else None
    r1 = result(0, f'{A} * {tens}0'); r2 = result(1, f'{A} * {ones}')
    r3 = result(2, f'{r1} + {r2}') if r1 and r2 else None
    r4 = result(3, f'{r3} - {D}') if r3 and len(w) == 4 else None
    return sum(x is not None for x in (r1, r2, r3, r4)) / 4

def format_reward(completions, answer, expression, **kwargs):
    # Exact match stays the main signal; A * BC - D questions earn the rest only by showing split working.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a, e in zip(texts, answer, expression):
        p = parse_answer(t); m = re.fullmatch(TWO_DIGIT, e)
        if not m: out.append(1.0 if p == int(a) else 0.1 if p != INVALID else 0.0)
        else:
            s = split_score(t, m)
            out.append(0.6 + 0.4 * s if p == int(a) else (0.1 if p != INVALID else 0.0) + 0.2 * s)
    return out

def split_reward(completions, answer, expression, **kwargs):
    # Structure first: on A * BC - D questions half the reward is for the split lines, and a correct
    # answer only earns the other half when the full split working is shown.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a, e in zip(texts, answer, expression):
        p = parse_answer(t); m = re.fullmatch(TWO_DIGIT, e); c = p == int(a)
        if p == INVALID: out.append(0.0)
        elif not m: out.append(1.0 if c else 0.1)
        else:
            s = split_score(t, m)
            out.append(0.5 * s + (0.5 if c and s == 1 else 0.1 if c else 0.0))
    return out

def chunk_reward(completions, answer, expression, **kwargs):
    # Exact match, with the full reward on A * BC - D questions only when the working is written out
    # (at least six calculation lines); a line count only, no arithmetic.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    out = []
    for t, a, e in zip(texts, answer, expression):
        p = parse_answer(t); c = p == int(a)
        if p == INVALID: out.append(0.0)
        elif not re.fullmatch(TWO_DIGIT, e): out.append(1.0 if c else 0.1)
        else:
            full = len([x for x in t.strip().splitlines() if x.strip()]) >= 7
            out.append((1.0 if full else 0.3) if c else (0.3 if full else 0.1))
    return out

REWARDS = {'basic': arithmetic_reward, 'shaped': shaped_reward, 'format': format_reward, 'split': split_reward, 'chunk': chunk_reward}

PROMPTS = {
    'basic': 'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42',
    'steps': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132',
    'split': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 34 * 27 - 15:\n34 * 20 = 680\n34 * 7 = 238\n680 + 238 = 918\n918 - 15 = 903\nFINAL: 903',
    'split2': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones. To subtract a two-digit number, subtract its tens first, then its ones.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 34 * 27 - 15:\n34 * 20 = 680\n34 * 7 = 238\n680 + 238 = 918\n918 - 10 = 908\n908 - 5 = 903\nFINAL: 903',
    'borrow': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 38 * 79 - 46:\n38 * 70 = 2660\n38 * 9 = 342\n2660 + 342 = 3002\n3002 - 46 = 2956\nFINAL: 2956',
    'order2': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones, and subtract before adding the ones part.\nExample for 34 * 27 - 15:\n34 * 20 = 680\n680 - 15 = 665\n34 * 7 = 238\n665 + 238 = 903\nFINAL: 903',
    'vote': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones, then get the answer three ways and give the value that at least two of them agree on.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 34 * 27 - 15:\n34 * 20 = 680\n34 * 7 = 238\n680 + 238 = 918 - 15 = 903\n680 - 15 = 665 + 238 = 903\n238 - 15 = 223 + 680 = 903\nFINAL: 903',
    'comp': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones. To subtract the last number, take its difference from 100, take 100 away from the total, add the difference to the last two digits, and add that to the hundreds.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 34 * 27 - 15:\n34 * 20 = 680\n34 * 7 = 238\n680 + 238 = 918\n100 - 15 = 85\n918 - 100 = 818\n18 + 85 = 103\n800 + 103 = 903\nFINAL: 903',
    'rev': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones. For every addition and subtraction, first write the digits of the result from right to left, then the result.\nExample for (52 - 19) * 4:\n52 - 19: 3 3 -> 33\n33 * 4 = 132\nFINAL: 132\nExample for 34 * 27 - 15:\n34 * 20 = 680\n34 * 7 = 238\n680 + 238: 8 1 9 -> 918\n918 - 15: 3 0 9 -> 903\nFINAL: 903',
    'low': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply by a two-digit number, multiply by its tens digit and by its ones digit. Subtract the last number from the ones product, add that result without its last digit to the tens product, and end the answer with that last digit. If the ones product is smaller than the last number, multiply by the tens and by the ones, add, then subtract.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 38 * 79 - 46:\n38 * 7 = 266\n38 * 9 = 342\n342 - 46 = 296\n266 + 29 = 295\nFINAL: 2956\nExample for 24 * 93 - 87:\n24 * 90 = 2160\n24 * 3 = 72\n2160 + 72 = 2232\n2232 - 87 = 2145\nFINAL: 2145',
    'chunk': 'Compute {expression}. Reply with only the intermediate calculations, one per line, no explanations, then a final line FINAL: followed by the integer answer. To multiply two two-digit numbers, split the second number into tens and ones. Add and subtract large numbers in two parts: the last two digits first, then the leading digits with the carry or borrow.\nExample for (52 - 19) * 4:\n52 - 19 = 33\n33 * 4 = 132\nFINAL: 132\nExample for 38 * 79 - 46:\n38 * 70 = 2660\n38 * 9 = 342\n60 + 42 = 102\n26 + 3 + 1 = 30\n2660 + 342 = 3002\n102 - 46 = 56\n30 - 1 = 29\n3002 - 46 = 2956\nFINAL: 2956',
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
    good = '34 * 20 = 680\n34 * 7 = 238\n680 + 238 = 918\n918 - 15 = 903\nFINAL: 903'
    f = format_reward([good, '34 * 27 - 15 = 918 - 15 = 903\nFINAL: 903', good.replace('903', '904'), 'FINAL: 1', 'FINAL: 85', 'x'],
                      [903, 903, 903, 903, 85, 85], ['34 * 27 - 15'] * 4 + ['47 + 38'] * 2)
    assert [round(x, 2) for x in f] == [1.0, 0.6, 0.3, 0.1, 1.0, 0.0], f
    f = split_reward([good, '34 * 27 - 15 = 918 - 15 = 903\nFINAL: 903', good.replace('903', '904'), '34 * 20 = 680\nFINAL: 1', 'x', 'FINAL: 85'],
                     [903] * 5 + [85], ['34 * 27 - 15'] * 5 + ['47 + 38'])
    assert [round(x, 3) for x in f] == [1.0, 0.1, 0.5, 0.125, 0.0, 1.0], f
    ch = '38 * 70 = 2660\n38 * 9 = 342\n60 + 42 = 102\n26 + 3 + 1 = 30\n2660 + 342 = 3002\n102 - 46 = 56\n30 - 1 = 29\n3002 - 46 = 2956\nFINAL: 2956'
    f = chunk_reward([ch, 'FINAL: 2956', ch.replace('2956', '2957'), 'FINAL: 1', 'x'], [2956] * 5, ['38 * 79 - 46'] * 5)
    assert f == [1.0, 0.3, 0.3, 0.1, 0.0], f
    print('Parser and reward tests passed.')
