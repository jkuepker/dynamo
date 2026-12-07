#!/usr/bin/env python3
"""Deterministic NAX-Draft-16 distillation corpus (assistant-completion style, Qwen4 chat template).

Output: one JSON object per line ``{"prompt": text, "kind": category}``.  Every prompt is a (multi-turn) Qwen4 chat
transcript whose length is drawn from a wide distribution (~1K .. ~7K chars, i.e. ~256 .. ~1.8K tokens) so the drafter
trains at both short and long context positions.

Categories (prompt counts at ``--scale 1.0``; counts scale linearly, floor 1 each, zero duplicate prompts):
  math 72 (GSM8K / CoT, 24 problem structures), algos 56 (Python / C++ / Rust / TS / Go algorithms, parametric),
  codegen 40 (data-model / handler / async / SQL / Bash / Metal code in 8 languages), code_qa 32 (unit tests,
  bug-fix explanations, code reviews), repo_code 64, repo_prose 40, tech_qa 40 (systems / ML / compiler / network /
  DB / OS prose), json_tool 44 (JSON schemas, OpenAPI, tool-call trajectories, YAML/TOML, SQL+tables), logs 32.
``--scale 1.0`` is ~420 prompts / ~1.2-1.4M chars (~330-400K tokens).  Repo source/prose chunks are read from the repo
but never from ``tools/eval`` (benchmark prompts) and any chunk mentioning it is dropped: zero benchmark leakage.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from math import comb, gcd
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LEAK = "tools/eval"
LENGTHS = [(1100, 3), (2000, 3), (3200, 4), (4600, 3), (6500, 2)]  # (target chars, weight)


THINK_P, NOTHINK_P = 0.88, 0.06  # remaining ~6%: explicit `/no_think` turn with the empty think block

_OPEN = ["The user is asking for {req}.", "Let's break down the request: {req}.", "First, let's check what is being asked: {req}.",
         "Okay, so the task is {req}.", "Let me think about {req}.", "Alright, the user wants {req}."]
_CODE = ["Let's pick a clean structure and the right types before writing anything.",
         "Edge cases first: empty input, a single element, and very large values.",
         "Wait, we also need to handle invalid input without crashing.",
         "Let's trace a small example: start from the base case and walk one step at a time.",
         "Complexity matters, so make sure the main loop is not quadratic when it does not need to be.",
         "Keep names consistent and add short comments only where the intent is not obvious.",
         "Now check the signature against how it will be called, and make sure nothing is mutated unexpectedly."]
_MATH = ["Let's define the quantities and write down what is known.",
         "First, let's set up the equation and check the units.",
         "Compute the intermediate value carefully, then substitute it into the next step.",
         "Wait, let me double-check that arithmetic by redoing it another way.",
         "Let's verify the result by plugging it back into the original statement.",
         "Does the answer make sense in magnitude? Yes, it is in a plausible range."]
_DATA = ["Let's decide the structure first: which fields are required and which are optional.",
         "The values should look realistic and be consistent with each other.",
         "Wait, the formatting must be valid, so check quotes, commas and indentation.",
         "Let's trace through one entry to make sure every field is filled in correctly."]
_TEXT = ["Let's start with the core idea, then add the details that matter in practice.",
         "The explanation should be accurate but not bloated, so pick the key mechanism and one trade-off.",
         "First, let's check the facts I am sure about, and keep the wording precise.",
         "Wait, a short concrete example would make this clearer than abstract wording.",
         "Think about the reader: what would they need to act on this?"]
_CLOSE = ["Now we can write out the solution cleanly.", "Okay, that covers it. Let me write the answer.",
          "I think the structure is settled, so let's put it together.", "That should be enough to answer clearly."]


def make_think(rng: random.Random, user: str, assistant: str, hint: str | None = None) -> str:
    """Natural multi-step reasoning (~150-600 chars) in the style of Qwen's thinking mode."""
    req = " ".join(user.strip().split("\n")[0].split())[:90].rstrip(" .:`")
    if "```" in assistant:
        pool = _CODE
    elif any(w in user.lower() for w in ("solve", "compute", "find", "how many", "how far", "probability")):
        pool = _MATH
    elif "{" in assistant[:40] or "|" in assistant[:40] or "<tool_call>" in assistant:
        pool = _DATA
    else:
        pool = _TEXT
    target = rng.randint(150, 520)
    parts = [rng.choice(_OPEN).format(req=req or "a response")]
    if hint:
        parts.append(hint.strip()[:160])
    steps = pool[:]
    rng.shuffle(steps)
    for st in steps:
        if sum(len(p) + 1 for p in parts) >= target:
            break
        parts.append(st)
    parts.append(rng.choice(_CLOSE))
    return " ".join(parts)[:620]


def chat(user: str, assistant: str, think: str | None = None, system: str | None = None,
         rng: random.Random | None = None) -> str:
    """Qwen4 chat turn. With ``rng``: ~88% thinking turns, ~6% plain, ~6% `/no_think` with an empty think block."""
    s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    if rng is not None:
        r = rng.random()
        if r < THINK_P:
            a = f"<think>\n{make_think(rng, user, assistant, think)}\n</think>\n\n{assistant}"
        elif r < THINK_P + NOTHINK_P:
            a = assistant
        else:
            user = f"{user} /no_think"
            a = f"<think>\n\n</think>\n\n{assistant}"
    else:
        a = f"<think>\n{think}\n</think>\n\n{assistant}" if think else assistant
    return f"{s}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"


def pick_len(rng: random.Random) -> int:
    return rng.choices([v for v, _ in LENGTHS], weights=[w for _, w in LENGTHS])[0]


def multi_turn(rng: random.Random, gen, target: int, system_p: float = 0.25) -> str:
    """Concatenate turns from ``gen(rng) -> (user, assistant, think|None)`` until ``target`` chars."""
    sysmsg = rng.choice(SYSTEMS) if rng.random() < system_p else None
    out, size = [], 0
    while size < target or not out:
        u, a, t = gen(rng)
        s = chat(u, a, think=t, system=sysmsg if not out else None, rng=rng)
        out.append(s)
        size += len(s)
    return "".join(out)


SYSTEMS = [
    "You are a helpful, precise assistant.",
    "You are a senior software engineer. Answer concisely and show working code.",
    "You are a patient math tutor. Show every step.",
    "You are a systems engineer who explains trade-offs clearly.",
]
NAMES = ["Priya", "Tomas", "Lena", "Kofi", "Mei", "Oskar", "Sana", "Diego", "Ingrid", "Ravi", "Noor", "Hugo", "Amara",
         "Yusuf", "Chen", "Elif", "Mateo", "Freya", "Anil", "Zoe"]
ITEMS = ["notebooks", "apples", "marbles", "tickets", "bolts", "stickers", "bottles", "cookies", "pencils", "seeds",
         "batteries", "postcards", "candles", "tiles"]
WORDS = ["buffer", "cache", "token", "queue", "index", "graph", "route", "shard", "frame", "batch", "node", "stream",
         "ledger", "window", "region", "packet", "record", "metric", "worker", "plan", "slot", "span", "cursor", "lease"]
VERBS = ["merge", "flush", "scan", "reduce", "split", "resolve", "encode", "decode", "fetch", "rebuild", "compact", "probe"]


def ident(rng: random.Random, kind: str = "snake") -> str:
    a, b = rng.choice(WORDS), rng.choice(WORDS)
    if kind == "camel":
        return a + b.capitalize()
    if kind == "pascal":
        return a.capitalize() + b.capitalize()
    return f"{a}_{b}"


# ================================================================ math / reasoning (24 structures)
def math_problem(rng: random.Random) -> tuple[str, str, str | None]:
    kind = rng.randrange(24)
    n, it = rng.choice(NAMES), rng.choice(ITEMS)
    if kind == 0:
        a, b, c = rng.randint(12, 60), rng.randint(3, 9), rng.randint(5, 40)
        q = f"{n} buys {b} packs of {it}, each pack holds {a} {it}. Then {n} gives away {c}. How many {it} remain?"
        t = f"{b} packs times {a} per pack is {b * a}. Subtract the {c} given away: {b * a - c}."
        ans = f"Step 1: total = {b} x {a} = {b * a}.\nStep 2: remaining = {b * a} - {c} = {b * a - c}.\n\n**Answer: {b * a - c}**"
    elif kind == 1:
        p, d = rng.choice([10, 15, 20, 25, 30, 40]), rng.randint(40, 400)
        tax = rng.choice([5, 8, 10])
        s = d * (100 - p) / 100
        f = s * (1 + tax / 100)
        q = f"A jacket costs ${d}. It is discounted by {p}% and then a {tax}% tax is applied to the sale price. What is the final price?"
        t = f"Discounted price = {d} * {(100 - p) / 100:.2f} = {s:.2f}. Tax: {s:.2f} * {1 + tax / 100:.2f} = {f:.2f}."
        ans = f"1. Sale price: ${d} x (1 - {p}/100) = ${s:.2f}\n2. Add tax: ${s:.2f} x {1 + tax / 100:.2f} = ${f:.2f}\n\n**Final price: ${f:.2f}**"
    elif kind == 2:
        x, m, k = rng.randint(2, 15), rng.randint(2, 9), rng.randint(1, 30)
        rhs = m * x + k
        q = f"Solve for x: {m}x + {k} = {rhs}."
        t = f"Subtract {k}: {m}x = {rhs - k}. Divide by {m}: x = {x}."
        ans = f"{m}x + {k} = {rhs}\n{m}x = {rhs} - {k} = {rhs - k}\nx = {rhs - k} / {m} = {x}\n\nCheck: {m}*{x} + {k} = {rhs}.\n\n**x = {x}**"
    elif kind == 3:
        nn, r = rng.randint(5, 14), rng.randint(2, 4)
        q = f"How many ways can a committee of {r} be chosen from {nn} people?"
        t = f"Order does not matter so use C({nn},{r}) = {nn}! / ({r}! * {nn - r}!)."
        ans = f"Use combinations: C({nn},{r}) = {nn}! / ({r}!({nn - r})!) = {comb(nn, r)}.\n\n**{comb(nn, r)} ways**"
    elif kind == 4:
        a1, dd, k = rng.randint(2, 9), rng.randint(2, 7), rng.randint(8, 30)
        tot = k * (2 * a1 + (k - 1) * dd) // 2
        q = f"An arithmetic sequence starts at {a1} with common difference {dd}. What is the sum of the first {k} terms?"
        t = f"S_n = n/2 * (2a + (n-1)d) = {k}/2 * ({2 * a1} + {(k - 1) * dd})."
        ans = f"S_{k} = {k}/2 x (2*{a1} + {k - 1}*{dd}) = {k}/2 x {2 * a1 + (k - 1) * dd} = {tot}.\n\n**Sum = {tot}**"
    elif kind == 5:
        v1, v2, tm = rng.randint(40, 70), rng.randint(50, 90), rng.randint(2, 6)
        q = f"Two trains leave the same station in opposite directions at {v1} km/h and {v2} km/h. How far apart are they after {tm} hours?"
        t = f"Relative separation speed is {v1}+{v2}={v1 + v2} km/h, times {tm} h."
        ans = f"Opposite directions, so speeds add: {v1} + {v2} = {v1 + v2} km/h.\nDistance = {v1 + v2} x {tm} = {(v1 + v2) * tm} km.\n\n**{(v1 + v2) * tm} km**"
    elif kind == 6:
        a, b = rng.randint(3, 15), rng.randint(3, 15)
        q = f"A rectangle has sides {a} cm and {b} cm. Find its area, perimeter and the length of its diagonal."
        t = f"Area = ab, perimeter = 2(a+b), diagonal = sqrt(a^2+b^2) = sqrt({a * a + b * b})."
        ans = (f"- Area: {a} x {b} = {a * b} cm^2\n- Perimeter: 2({a} + {b}) = {2 * (a + b)} cm\n"
               f"- Diagonal: sqrt({a}^2 + {b}^2) = sqrt({a * a + b * b}) = {(a * a + b * b) ** 0.5:.3f} cm")
    elif kind == 7:
        a, b = rng.randint(3, 12), rng.randint(4, 15)
        q = f"{n} can paint a fence in {a} hours and a friend can do it in {b} hours. How long do they take together?"
        tt = a * b / (a + b)
        t = f"Rates add: 1/{a} + 1/{b} = {a + b}/{a * b}. Time = {a * b}/{a + b}."
        ans = f"Rate of {n}: 1/{a} per hour. Friend: 1/{b} per hour.\nCombined: 1/{a} + 1/{b} = {a + b}/{a * b} per hour.\nTime = {a * b}/{a + b} = {tt:.3f} hours.\n\n**About {tt:.2f} hours**"
    elif kind == 8:
        a, b, c = rng.randint(3, 9), rng.randint(4, 12), rng.randint(15, 30)
        net = 1 / a - 1 / c
        q = f"A tank is filled by pipe A in {a} hours; a drain empties a full tank in {c} hours. With the drain open, how long does pipe A take to fill the empty tank?"
        t = f"Net rate = 1/{a} - 1/{c} = {c - a}/{a * c}. Time = {a * c}/{c - a}."
        ans = f"Net fill rate = 1/{a} - 1/{c} = {c - a}/{a * c}.\nTime = 1 / net = {a * c}/{c - a} = {1 / net:.3f} hours.\n\n**{1 / net:.2f} hours**"
    elif kind == 9:
        v1, p1, v2, p2 = rng.randint(2, 9), rng.choice([10, 20, 30]), rng.randint(2, 9), rng.choice([40, 50, 60])
        pur = (v1 * p1 + v2 * p2) / (v1 + v2)
        q = f"Mix {v1} litres of a {p1}% acid solution with {v2} litres of a {p2}% solution. What is the concentration of the mixture?"
        t = f"Acid = {v1}*{p1}/100 + {v2}*{p2}/100 over {v1 + v2} litres."
        ans = f"Acid in first: {v1 * p1 / 100:.2f} L; second: {v2 * p2 / 100:.2f} L.\nTotal acid = {(v1 * p1 + v2 * p2) / 100:.2f} L in {v1 + v2} L.\nConcentration = {pur:.2f}%.\n\n**{pur:.2f}%**"
    elif kind == 10:
        b, e, m = rng.randint(2, 12), rng.randint(5, 40), rng.choice([7, 11, 13, 17, 19, 23])
        q = f"Compute {b}^{e} mod {m}."
        t = f"Use repeated squaring modulo {m}."
        steps, cur = [], 1
        for i in range(1, min(e, 6) + 1):
            cur = cur * b % m
            steps.append(f"{b}^{i} mod {m} = {cur}")
        ans = "Reduce step by step:\n" + "\n".join(f"- {s}" for s in steps) + f"\n\nContinuing with fast exponentiation gives {pow(b, e, m)}.\n\n**{b}^{e} mod {m} = {pow(b, e, m)}**"
    elif kind == 11:
        a, b = rng.randint(12, 150), rng.randint(12, 150)
        g = gcd(a, b)
        q = f"Find the GCD and LCM of {a} and {b}."
        t = f"Euclid: gcd({a},{b}). lcm = a*b/gcd."
        seq, x, y = [], a, b
        while y:
            seq.append(f"{x} = {x // y} x {y} + {x % y}")
            x, y = y, x % y
        ans = "Euclidean algorithm:\n" + "\n".join(f"- {s}" for s in seq) + f"\n\nGCD = {g}. LCM = {a} x {b} / {g} = {a * b // g}.\n\n**GCD {g}, LCM {a * b // g}**"
    elif kind == 12:
        r, bl = rng.randint(3, 9), rng.randint(3, 9)
        tot = r + bl
        pr = r * (r - 1) / (tot * (tot - 1))
        q = f"A bag has {r} red and {bl} blue balls. Two are drawn without replacement. What is the probability both are red?"
        t = f"P = {r}/{tot} * {r - 1}/{tot - 1}."
        ans = f"First red: {r}/{tot}. Second red given first: {r - 1}/{tot - 1}.\nProduct = {r * (r - 1)}/{tot * (tot - 1)} = {pr:.4f}.\n\n**P = {pr:.4f}**"
    elif kind == 13:
        x, y = rng.randint(1, 9), rng.randint(1, 9)
        a1, b1, a2, b2 = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 5)
        if a1 * b2 == a2 * b1:
            b2 += 1
        c1, c2 = a1 * x + b1 * y, a2 * x + b2 * y
        det = a1 * b2 - a2 * b1
        q = f"Solve the system: {a1}x + {b1}y = {c1} and {a2}x + {b2}y = {c2}."
        t = f"Cramer's rule with determinant {det}."
        ans = f"Determinant D = {a1}*{b2} - {b1}*{a2} = {det}.\nDx = {c1}*{b2} - {b1}*{c2} = {c1 * b2 - b1 * c2}, so x = {x}.\nDy = {a1}*{c2} - {c1}*{a2} = {a1 * c2 - c1 * a2}, so y = {y}.\n\n**x = {x}, y = {y}**"
    elif kind == 14:
        r1, r2 = rng.randint(-6, 8), rng.randint(-6, 8)
        bb, cc = -(r1 + r2), r1 * r2
        disc = bb * bb - 4 * cc
        q = f"Find the roots of x^2 + ({bb})x + ({cc}) = 0."
        t = f"Discriminant = {bb}^2 - 4*{cc} = {disc}."
        ans = f"Discriminant: {bb}^2 - 4(1)({cc}) = {disc}.\nsqrt = {int(disc ** 0.5)}.\nx = ({-bb} +- {int(disc ** 0.5)}) / 2.\n\n**x = {r1} or x = {r2}**"
    elif kind == 15:
        a, b = rng.choice([(3, 4), (5, 12), (8, 15), (7, 24), (20, 21)])
        q = f"A right triangle has legs {a} and {b}. Find the hypotenuse, sin and cos of the angle opposite the leg {a}."
        h = (a * a + b * b) ** 0.5
        t = f"Hypotenuse = sqrt({a * a} + {b * b}) = {h:.0f}."
        ans = f"Hypotenuse = sqrt({a}^2 + {b}^2) = {h:.0f}.\nsin = opposite/hypotenuse = {a}/{h:.0f} = {a / h:.4f}.\ncos = adjacent/hypotenuse = {b}/{h:.0f} = {b / h:.4f}."
    elif kind == 16:
        a, r_, k = rng.randint(1, 6), rng.choice([2, 3]), rng.randint(4, 9)
        tot = a * (r_ ** k - 1) // (r_ - 1)
        q = f"Find the sum of the first {k} terms of the geometric series {a}, {a * r_}, {a * r_ ** 2}, ..."
        t = f"S_n = a(r^n - 1)/(r - 1) with a={a}, r={r_}, n={k}."
        ans = f"S_{k} = {a} x ({r_}^{k} - 1)/({r_} - 1) = {a} x {r_ ** k - 1}/{r_ - 1} = {tot}.\n\n**{tot}**"
    elif kind == 17:
        xs = [rng.randint(2, 30) for _ in range(rng.randint(5, 9))]
        mean = sum(xs) / len(xs)
        sx = sorted(xs)
        med = sx[len(sx) // 2] if len(sx) % 2 else (sx[len(sx) // 2 - 1] + sx[len(sx) // 2]) / 2
        var = sum((x - mean) ** 2 for x in xs) / len(xs)
        q = f"For the data {xs}, compute the mean, median and population standard deviation."
        t = f"Sum = {sum(xs)}, n = {len(xs)}."
        ans = f"Mean = {sum(xs)}/{len(xs)} = {mean:.3f}.\nSorted: {sx}, median = {med}.\nVariance = {var:.3f}, std = {var ** 0.5:.3f}."
    elif kind == 18:
        km, h = rng.randint(30, 400), rng.randint(2, 6)
        q = f"A car travels {km} km in {h} hours. Express its average speed in km/h, m/s and miles/h (1 mile = 1.609 km)."
        t = f"{km}/{h} km/h; divide by 3.6 for m/s."
        sp = km / h
        ans = f"Speed = {km}/{h} = {sp:.2f} km/h.\nIn m/s: {sp:.2f}/3.6 = {sp / 3.6:.2f}.\nIn mph: {sp:.2f}/1.609 = {sp / 1.609:.2f}."
    elif kind == 19:
        pr, rt, yr = rng.choice([500, 1000, 2500, 5000]), rng.choice([3, 4, 5, 6]), rng.randint(2, 6)
        amt = pr * (1 + rt / 100) ** yr
        q = f"${pr} is invested at {rt}% annual interest compounded yearly. What is the value after {yr} years?"
        t = f"A = P(1+r)^t = {pr} * {1 + rt / 100:.2f}^{yr}."
        ans = f"A = {pr} x (1 + {rt}/100)^{yr} = {pr} x {(1 + rt / 100) ** yr:.4f} = ${amt:.2f}.\nInterest earned = ${amt - pr:.2f}.\n\n**${amt:.2f}**"
    elif kind == 20:
        cp, mk, ds = rng.randint(20, 90), rng.choice([20, 30, 40, 50]), rng.choice([5, 10, 15])
        mp = cp * (1 + mk / 100)
        sp = mp * (1 - ds / 100)
        q = f"A shop buys a gadget for ${cp}, marks it up {mk}%, then sells it at a {ds}% discount. What is the profit?"
        t = f"Marked = {mp:.2f}, sale = {sp:.2f}, profit = sale - cost."
        ans = f"Marked price = {cp} x {1 + mk / 100:.2f} = ${mp:.2f}.\nSale price = ${mp:.2f} x {1 - ds / 100:.2f} = ${sp:.2f}.\nProfit = ${sp:.2f} - ${cp} = ${sp - cp:.2f}."
    elif kind == 21:
        a, k = rng.randint(4, 12), rng.randint(2, 5)
        m = rng.randint(2, 6)
        q = f"{n} is {k} times as old as a cousin who is {a} years old. In {m} years, how old will {n} be?"
        t = f"Now: {k}*{a} = {k * a}. Then add {m}."
        ans = f"{n} is {k} x {a} = {k * a} years old now.\nIn {m} years: {k * a} + {m} = {k * a + m}.\n\n**{k * a + m} years**"
    elif kind == 22:
        a, b, tot = rng.randint(2, 7), rng.randint(2, 7), rng.randint(5, 20)
        total = (a + b) * tot
        q = f"${total} is split between two people in the ratio {a}:{b}. How much does each get?"
        t = f"Parts = {a}+{b} = {a + b}; one part = {tot}."
        ans = f"Total parts = {a} + {b} = {a + b}. One part = {total}/{a + b} = ${tot}.\nFirst: {a} x {tot} = ${a * tot}.\nSecond: {b} x {tot} = ${b * tot}."
    else:
        v = rng.randint(30, 400)
        fs, x, d = [], v, 2
        while x > 1 and d < 60:
            while x % d == 0:
                fs.append(d)
                x //= d
            d += 1
        if x > 1:
            fs.append(x)
        q = f"Give the prime factorization of {v} and its number of positive divisors."
        t = "Divide by the smallest primes repeatedly."
        cnt = 1
        for p_ in set(fs):
            cnt *= fs.count(p_) + 1
        ans = f"Repeated division gives {v} = {' x '.join(map(str, fs))}.\nDivisor count = product of (exponent + 1) = {cnt}.\n\n**{v} = {' x '.join(map(str, fs))}, {cnt} divisors**"
    return q, ans, t


# ================================================================ algorithms (parametric templates)
def algo_python(rng: random.Random) -> tuple[str, str, str | None]:
    k = rng.randrange(14)
    f = ident(rng)
    c = ident(rng, "pascal")
    if k == 0:
        task, code = f"Implement binary search returning the first index >= target in Python (`{f}`).", (
            f"def {f}(xs: list[int], target: int) -> int:\n    lo, hi = 0, len(xs)\n    while lo < hi:\n        mid = (lo + hi) // 2\n"
            f"        if xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n")
    elif k == 1:
        task, code = f"Write a union-find (`{c}`) with path compression and union by size.", (
            f"class {c}:\n    def __init__(self, n: int) -> None:\n        self.parent = list(range(n))\n        self.size = [1] * n\n\n"
            f"    def find(self, x: int) -> int:\n        while self.parent[x] != x:\n            self.parent[x] = self.parent[self.parent[x]]\n            x = self.parent[x]\n        return x\n\n"
            f"    def union(self, a: int, b: int) -> bool:\n        ra, rb = self.find(a), self.find(b)\n        if ra == rb:\n            return False\n"
            f"        if self.size[ra] < self.size[rb]:\n            ra, rb = rb, ra\n        self.parent[rb] = ra\n        self.size[ra] += self.size[rb]\n        return True\n")
    elif k == 2:
        task, code = f"Write `{f}` that returns a topological order of a DAG given as an adjacency dict, or raises on a cycle.", (
            f"from collections import deque\n\n\ndef {f}(adj: dict[str, list[str]]) -> list[str]:\n    indeg = {{u: 0 for u in adj}}\n    for u in adj:\n        for v in adj[u]:\n            indeg[v] = indeg.get(v, 0) + 1\n"
            f"    q = deque(u for u, d in indeg.items() if d == 0)\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in adj.get(u, []):\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n"
            f"    if len(order) != len(indeg):\n        raise ValueError('cycle detected')\n    return order\n")
    elif k == 3:
        w = rng.randint(3, 9)
        task, code = f"Solve 0/1 knapsack with capacity as a parameter (example capacity {w * 10}) using DP in Python.", (
            f"def {f}(weights: list[int], values: list[int], cap: int) -> int:\n    dp = [0] * (cap + 1)\n    for w, v in zip(weights, values):\n        for c in range(cap, w - 1, -1):\n            dp[c] = max(dp[c], dp[c - w] + v)\n    return dp[cap]\n")
    elif k == 4:
        task, code = f"Implement longest increasing subsequence length in O(n log n) as `{f}`.", (
            f"from bisect import bisect_left\n\n\ndef {f}(xs: list[int]) -> int:\n    tails: list[int] = []\n    for x in xs:\n        i = bisect_left(tails, x)\n        if i == len(tails):\n            tails.append(x)\n        else:\n            tails[i] = x\n    return len(tails)\n")
    elif k == 5:
        task, code = f"Write a merge sort named `{f}` that is stable.", (
            f"def {f}(xs: list[int]) -> list[int]:\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    left, right = {f}(xs[:mid]), {f}(xs[mid:])\n    out, i, j = [], 0, 0\n"
            f"    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    out.extend(left[i:]); out.extend(right[j:])\n    return out\n")
    elif k == 6:
        task, code = f"Write a trie class `{c}` with insert, search and prefix listing.", (
            f"class {c}:\n    def __init__(self) -> None:\n        self.children: dict[str, '{c}'] = {{}}\n        self.end = False\n\n    def insert(self, word: str) -> None:\n        node = self\n        for ch in word:\n            node = node.children.setdefault(ch, {c}())\n        node.end = True\n\n"
            f"    def with_prefix(self, prefix: str) -> list[str]:\n        node = self\n        for ch in prefix:\n            if ch not in node.children:\n                return []\n            node = node.children[ch]\n        out: list[str] = []\n        def walk(n: '{c}', acc: str) -> None:\n            if n.end:\n                out.append(acc)\n            for ch in sorted(n.children):\n                walk(n.children[ch], acc + ch)\n        walk(node, prefix)\n        return out\n")
    elif k == 7:
        task, code = f"Implement a BFS shortest path on a grid with obstacles (`{f}`).", (
            f"from collections import deque\n\n\ndef {f}(grid: list[str], start: tuple[int, int], goal: tuple[int, int]) -> int:\n    rows, cols = len(grid), len(grid[0])\n    seen = {{start}}\n    q = deque([(start, 0)])\n    while q:\n        (r, c), d = q.popleft()\n        if (r, c) == goal:\n            return d\n"
            f"        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n            nr, nc = r + dr, c + dc\n            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != '#' and (nr, nc) not in seen:\n                seen.add((nr, nc))\n                q.append(((nr, nc), d + 1))\n    return -1\n")
    elif k == 8:
        task, code = f"Write a sliding-window maximum function `{f}` using a monotonic deque.", (
            f"from collections import deque\n\n\ndef {f}(xs: list[int], k: int) -> list[int]:\n    dq: deque[int] = deque()\n    out: list[int] = []\n    for i, x in enumerate(xs):\n        while dq and xs[dq[-1]] <= x:\n            dq.pop()\n        dq.append(i)\n        if dq[0] <= i - k:\n            dq.popleft()\n        if i >= k - 1:\n            out.append(xs[dq[0]])\n    return out\n")
    elif k == 9:
        task, code = f"Implement a min-heap based k-way merge of sorted lists (`{f}`).", (
            f"import heapq\n\n\ndef {f}(lists: list[list[int]]) -> list[int]:\n    heap = [(l[0], i, 0) for i, l in enumerate(lists) if l]\n    heapq.heapify(heap)\n    out: list[int] = []\n    while heap:\n        v, i, j = heapq.heappop(heap)\n        out.append(v)\n        if j + 1 < len(lists[i]):\n            heapq.heappush(heap, (lists[i][j + 1], i, j + 1))\n    return out\n")
    elif k == 10:
        task, code = f"Write a memoized `{f}` computing the number of ways to climb n stairs with steps of 1, 2 or 3.", (
            f"from functools import lru_cache\n\n\n@lru_cache(maxsize=None)\ndef {f}(n: int) -> int:\n    if n < 0:\n        return 0\n    if n == 0:\n        return 1\n    return {f}(n - 1) + {f}(n - 2) + {f}(n - 3)\n")
    elif k == 11:
        task, code = f"Write an expression evaluator `{f}` supporting + - * / and parentheses (recursive descent).", (
            f"import re\n\n\ndef {f}(src: str) -> float:\n    toks = re.findall(r'\\d+\\.?\\d*|[-+*/()]', src)\n    pos = 0\n\n    def peek() -> str | None:\n        return toks[pos] if pos < len(toks) else None\n\n    def eat() -> str:\n        nonlocal pos\n        pos += 1\n        return toks[pos - 1]\n\n"
            f"    def atom() -> float:\n        t = eat()\n        if t == '(':\n            v = expr()\n            eat()\n            return v\n        if t == '-':\n            return -atom()\n        return float(t)\n\n    def term() -> float:\n        v = atom()\n        while peek() in ('*', '/'):\n            v = v * atom() if eat() == '*' else v / atom()\n        return v\n\n    def expr() -> float:\n        v = term()\n        while peek() in ('+', '-'):\n            v = v + term() if eat() == '+' else v - term()\n        return v\n\n    return expr()\n")
    elif k == 12:
        task, code = f"Write a function `{f}` computing the prefix sums and answering range-sum queries.", (
            f"class {c}:\n    def __init__(self, xs: list[int]) -> None:\n        self.pre = [0]\n        for x in xs:\n            self.pre.append(self.pre[-1] + x)\n\n    def query(self, lo: int, hi: int) -> int:\n        \"\"\"Sum of xs[lo:hi].\"\"\"\n        return self.pre[hi] - self.pre[lo]\n")
    else:
        task, code = f"Implement an LRU cache `{c}` with O(1) get/put.", (
            f"from collections import OrderedDict\n\n\nclass {c}:\n    def __init__(self, capacity: int) -> None:\n        self.capacity = capacity\n        self._d: OrderedDict[int, int] = OrderedDict()\n\n    def get(self, key: int) -> int:\n        if key not in self._d:\n            return -1\n        self._d.move_to_end(key)\n        return self._d[key]\n\n"
            f"    def put(self, key: int, value: int) -> None:\n        self._d[key] = value\n        self._d.move_to_end(key)\n        if len(self._d) > self.capacity:\n            self._d.popitem(last=False)\n")
    cx = rng.choice(["O(n)", "O(n log n)", "O(n^2)", "O(log n)", "O(V + E)", "O(n * W)"])
    ans = f"Here is an implementation:\n\n```python\n{code}```\n\nTypical complexity for this approach is {cx} in the relevant size, with {rng.choice(['constant', 'linear', 'logarithmic'])} extra memory beyond the input."
    return task, ans, f"Plan: {task} Keep it idiomatic, handle empty input, no third-party dependencies."


def algo_native(rng: random.Random) -> tuple[str, str, str | None]:
    k = rng.randrange(9)
    f, c = ident(rng), ident(rng, "pascal")
    cc, cam = ident(rng, "camel"), ident(rng, "camel")
    if k == 0:
        t, lang, code = f"Write a thread-safe bounded queue `{c}` in C++20.", "cpp", (
            f"#include <condition_variable>\n#include <deque>\n#include <mutex>\n#include <optional>\n\ntemplate <typename T>\nclass {c} {{\npublic:\n    explicit {c}(std::size_t cap) : cap_(cap) {{}}\n\n    void push(T v) {{\n        std::unique_lock lk(mu_);\n        not_full_.wait(lk, [&] {{ return q_.size() < cap_; }});\n        q_.push_back(std::move(v));\n        not_empty_.notify_one();\n    }}\n\n"
            f"    std::optional<T> pop() {{\n        std::unique_lock lk(mu_);\n        not_empty_.wait(lk, [&] {{ return !q_.empty(); }});\n        T v = std::move(q_.front());\n        q_.pop_front();\n        not_full_.notify_one();\n        return v;\n    }}\n\nprivate:\n    std::size_t cap_;\n    std::deque<T> q_;\n    std::mutex mu_;\n    std::condition_variable not_empty_, not_full_;\n}};\n")
    elif k == 1:
        t, lang, code = f"Write Dijkstra in Rust as `{f}`.", "rust", (
            f"use std::cmp::Reverse;\nuse std::collections::BinaryHeap;\n\npub fn {f}(adj: &[Vec<(usize, u64)>], src: usize) -> Vec<u64> {{\n    let mut dist = vec![u64::MAX; adj.len()];\n    let mut heap = BinaryHeap::new();\n    dist[src] = 0;\n    heap.push(Reverse((0u64, src)));\n    while let Some(Reverse((d, u))) = heap.pop() {{\n        if d > dist[u] {{\n            continue;\n        }}\n        for &(v, w) in &adj[u] {{\n            let nd = d + w;\n            if nd < dist[v] {{\n                dist[v] = nd;\n                heap.push(Reverse((nd, v)));\n            }}\n        }}\n    }}\n    dist\n}}\n")
    elif k == 2:
        t, lang, code = f"Give me a debounce helper `{cc}` in TypeScript.", "typescript", (
            f"export function {cc}<T extends (...args: any[]) => void>(fn: T, waitMs: number): (...args: Parameters<T>) => void {{\n  let timer: ReturnType<typeof setTimeout> | undefined;\n  return (...args: Parameters<T>) => {{\n    if (timer !== undefined) clearTimeout(timer);\n    timer = setTimeout(() => fn(...args), waitMs);\n  }};\n}}\n")
    elif k == 3:
        n_ = rng.randint(2, 8)
        t, lang, code = f"Write a Go worker pool with {n_} workers, named `{c}`.", "go", (
            f"package pool\n\nimport \"sync\"\n\nfunc {c}(jobs []func()) {{\n\tch := make(chan func())\n\tvar wg sync.WaitGroup\n\tfor i := 0; i < {n_}; i++ {{\n\t\twg.Add(1)\n\t\tgo func() {{\n\t\t\tdefer wg.Done()\n\t\t\tfor job := range ch {{\n\t\t\t\tjob()\n\t\t\t}}\n\t\t}}()\n\t}}\n\tfor _, j := range jobs {{\n\t\tch <- j\n\t}}\n\tclose(ch)\n\twg.Wait()\n}}\n")
    elif k == 4:
        t, lang, code = f"Show a Metal compute kernel `{f}` that scales a float buffer and adds a bias.", "metal", (
            f"#include <metal_stdlib>\nusing namespace metal;\n\nkernel void {f}(device const float* x [[buffer(0)]],\n                  device float* y [[buffer(1)]],\n                  constant float& scale [[buffer(2)]],\n                  constant float& bias [[buffer(3)]],\n                  constant uint& n [[buffer(4)]],\n                  uint gid [[thread_position_in_grid]]) {{\n    if (gid < n) {{\n        y[gid] = x[gid] * scale + bias;\n    }}\n}}\n")
    elif k == 5:
        t, lang, code = f"Write a C++ function `{f}` that computes a rolling hash over a string and counts distinct substrings of length k.", "cpp", (
            f"#include <cstdint>\n#include <string>\n#include <unordered_set>\n\nstd::size_t {f}(const std::string& s, std::size_t k) {{\n    if (k == 0 || s.size() < k) return 0;\n    constexpr std::uint64_t B = 1315423911ULL;\n    std::uint64_t pw = 1, h = 0;\n    for (std::size_t i = 0; i < k; ++i) {{\n        h = h * B + static_cast<unsigned char>(s[i]);\n        if (i + 1 < k) pw *= B;\n    }}\n    std::unordered_set<std::uint64_t> seen{{h}};\n    for (std::size_t i = k; i < s.size(); ++i) {{\n        h = (h - static_cast<unsigned char>(s[i - k]) * pw) * B + static_cast<unsigned char>(s[i]);\n        seen.insert(h);\n    }}\n    return seen.size();\n}}\n")
    elif k == 6:
        t, lang, code = f"Implement a simple LRU-free ring buffer `{c}` in Rust with push and iteration.", "rust", (
            f"pub struct {c}<T> {{\n    buf: Vec<Option<T>>,\n    head: usize,\n    len: usize,\n}}\n\nimpl<T: Clone> {c}<T> {{\n    pub fn new(cap: usize) -> Self {{\n        Self {{ buf: vec![None; cap], head: 0, len: 0 }}\n    }}\n\n    pub fn push(&mut self, v: T) {{\n        let cap = self.buf.len();\n        let idx = (self.head + self.len) % cap;\n        self.buf[idx] = Some(v);\n        if self.len < cap {{\n            self.len += 1;\n        }} else {{\n            self.head = (self.head + 1) % cap;\n        }}\n    }}\n\n    pub fn iter(&self) -> impl Iterator<Item = &T> + '_ {{\n        (0..self.len).filter_map(move |i| self.buf[(self.head + i) % self.buf.len()].as_ref())\n    }}\n}}\n")
    elif k == 7:
        t, lang, code = f"Write a TypeScript async `{cam}` that retries a promise-returning function with exponential backoff.", "typescript", (
            f"export async function {cam}<T>(fn: () => Promise<T>, retries = 5, baseMs = 100): Promise<T> {{\n  let lastErr: unknown;\n  for (let attempt = 0; attempt <= retries; attempt++) {{\n    try {{\n      return await fn();\n    }} catch (err) {{\n      lastErr = err;\n      const delay = baseMs * 2 ** attempt + Math.random() * baseMs;\n      await new Promise((r) => setTimeout(r, delay));\n    }}\n  }}\n  throw lastErr;\n}}\n")
    else:
        t, lang, code = f"Write a Go function `{c}` that reads lines from stdin and prints word frequencies sorted descending.", "go", (
            f"package main\n\nimport (\n\t\"bufio\"\n\t\"fmt\"\n\t\"os\"\n\t\"sort\"\n\t\"strings\"\n)\n\nfunc {c}() {{\n\tcounts := map[string]int{{}}\n\tsc := bufio.NewScanner(os.Stdin)\n\tfor sc.Scan() {{\n\t\tfor _, w := range strings.Fields(strings.ToLower(sc.Text())) {{\n\t\t\tcounts[w]++\n\t\t}}\n\t}}\n\tkeys := make([]string, 0, len(counts))\n\tfor k := range counts {{\n\t\tkeys = append(keys, k)\n\t}}\n\tsort.Slice(keys, func(i, j int) bool {{ return counts[keys[i]] > counts[keys[j]] }})\n\tfor _, k := range keys {{\n\t\tfmt.Printf(\"%6d %s\\n\", counts[k], k)\n\t}}\n}}\n")
    ans = f"Here is an implementation:\n\n```{lang}\n{code}```\n\nIt handles the empty case and avoids unnecessary copies."
    return t, ans, f"The user wants: {t} Keep it idiomatic and self-contained."


# ================================================================ generated data-model / handler code
FIELDS = [("id", "int"), ("name", "str"), ("price", "float"), ("count", "int"), ("active", "bool"), ("label", "str"),
          ("score", "float"), ("created", "int"), ("owner", "str"), ("weight", "float"), ("email", "str"), ("ttl", "int"),
          ("ratio", "float"), ("enabled", "bool"), ("region", "str"), ("version", "int")]
CLASSES = ["Order", "Sensor", "Account", "Shipment", "Ticket", "Reading", "Invoice", "Device", "Session", "Task", "Lease",
           "Policy", "Backup", "Cluster", "Release", "Alert"]
PY_T = {"int": "int", "str": "str", "float": "float", "bool": "bool"}
TS_T = {"int": "number", "str": "string", "float": "number", "bool": "boolean"}
RS_T = {"int": "i64", "str": "String", "float": "f64", "bool": "bool"}
CPP_T = {"int": "std::int64_t", "str": "std::string", "float": "double", "bool": "bool"}
GO_T = {"int": "int64", "str": "string", "float": "float64", "bool": "bool"}
SQL_T = {"int": "BIGINT", "str": "TEXT", "float": "DOUBLE PRECISION", "bool": "BOOLEAN"}


def codegen(rng: random.Random) -> tuple[str, str, str | None]:
    lang = rng.choice(["python", "ts", "rust", "cpp", "go", "sql", "bash", "async_py", "py_cli"])
    cls = rng.choice(CLASSES) + rng.choice(["", "Record", "Entry", "State"])
    fs = rng.sample(FIELDS, rng.randint(3, 6))
    names = ", ".join(n for n, _ in fs)
    if lang == "python":
        body = "\n".join(f"    {n}: {PY_T[t]}" for n, t in fs)
        m = "\n".join(f"    def with_{n}(self, value: {PY_T[t]}) -> \"{cls}\":\n        \"\"\"Return a copy with `{n}` replaced.\"\"\"\n        return replace(self, {n}=value)\n" for n, t in fs)
        code = f"from dataclasses import dataclass, replace\n\n\n@dataclass(frozen=True)\nclass {cls}:\n{body}\n\n{m}\n    def to_dict(self) -> dict[str, object]:\n        return {{{', '.join(repr(n) + ': self.' + n for n, _ in fs)}}}\n"
        q, fence = f"Write a Python data model for `{cls}` with fields {names}.", "python"
    elif lang == "ts":
        body = "\n".join(f"  {n}: {TS_T[t]};" for n, t in fs)
        code = (f"export interface {cls} {{\n{body}\n}}\n\nexport class {cls}Store {{\n  private items = new Map<number, {cls}>();\n\n  upsert(item: {cls}): void {{\n    this.items.set(item.{fs[0][0]} as unknown as number, item);\n  }}\n\n"
                f"  filter(pred: (x: {cls}) => boolean): {cls}[] {{\n    return [...this.items.values()].filter(pred);\n  }}\n\n  count(): number {{\n    return this.items.size;\n  }}\n}}\n")
        q, fence = f"Write a TypeScript interface and in-memory store for `{cls}` with fields {names}.", "typescript"
    elif lang == "rust":
        body = "\n".join(f"    pub {n}: {RS_T[t]}," for n, t in fs)
        m = "\n".join(f"    pub fn with_{n}(mut self, value: {RS_T[t]}) -> Self {{\n        self.{n} = value;\n        self\n    }}\n" for n, t in fs)
        code = f"#[derive(Debug, Clone, PartialEq)]\npub struct {cls} {{\n{body}\n}}\n\nimpl {cls} {{\n{m}}}\n"
        q, fence = f"Write a Rust struct `{cls}` with builder-style setters for {names}.", "rust"
    elif lang == "cpp":
        body = "\n".join(f"    {CPP_T[t]} {n}_{{}};" for n, t in fs)
        m = "\n".join(f"    const {CPP_T[t]}& {n}() const noexcept {{ return {n}_; }}\n    {cls}& set_{n}({CPP_T[t]} v) {{ {n}_ = std::move(v); return *this; }}\n" for n, t in fs)
        code = f"#include <cstdint>\n#include <string>\n#include <utility>\n\nclass {cls} {{\npublic:\n{m}\nprivate:\n{body}\n}};\n"
        q, fence = f"Write a C++20 class `{cls}` with accessors and fluent setters for {names}.", "cpp"
    elif lang == "go":
        body = "\n".join(f"\t{n.capitalize()} {GO_T[t]} `json:\"{n}\"`" for n, t in fs)
        code = f"package model\n\nimport \"encoding/json\"\n\ntype {cls} struct {{\n{body}\n}}\n\nfunc Parse{cls}(b []byte) (*{cls}, error) {{\n\tvar v {cls}\n\tif err := json.Unmarshal(b, &v); err != nil {{\n\t\treturn nil, err\n\t}}\n\treturn &v, nil\n}}\n"
        q, fence = f"Write a Go struct `{cls}` with JSON tags for {names} and a parser.", "go"
    elif lang == "sql":
        tbl = cls.lower() + "s"
        cols = ",\n".join(f"    {n} {SQL_T[t]}{' NOT NULL' if i == 0 else ''}" for i, (n, t) in enumerate(fs))
        code = (f"CREATE TABLE {tbl} (\n{cols},\n    PRIMARY KEY ({fs[0][0]})\n);\n\nCREATE INDEX idx_{tbl}_{fs[1][0]} ON {tbl} ({fs[1][0]});\n\n"
                f"SELECT {fs[1][0]}, COUNT(*) AS n, AVG({next((n for n, t in fs if t == 'float'), fs[0][0])}) AS avg_val\nFROM {tbl}\nGROUP BY {fs[1][0]}\nHAVING COUNT(*) > {rng.randint(1, 9)}\nORDER BY n DESC\nLIMIT {rng.choice([10, 20, 50])};\n")
        q, fence = f"Write PostgreSQL DDL for `{cls}` with columns {names}, an index, and an aggregate query.", "sql"
    elif lang == "bash":
        d, ext = rng.choice(["logs", "data", "dumps", "traces"]), rng.choice(["log", "csv", "json", "txt"])
        code = (f"#!/usr/bin/env bash\nset -euo pipefail\n\nDIR=\"${{1:-./{d}}}\"\nOUT=\"${{2:-summary.txt}}\"\n\n: > \"$OUT\"\nfor f in \"$DIR\"/*.{ext}; do\n  [ -e \"$f\" ] || continue\n  lines=$(wc -l < \"$f\")\n  size=$(stat -c %s \"$f\" 2>/dev/null || stat -f %z \"$f\")\n  printf '%s\\t%s\\t%s\\n' \"$(basename \"$f\")\" \"$lines\" \"$size\" >> \"$OUT\"\ndone\nsort -k2 -nr \"$OUT\" | head -n {rng.choice([5, 10, 20])}\n")
        q, fence = f"Write a Bash script that summarizes every .{ext} file in a directory (name, line count, size).", "bash"
    elif lang == "async_py":
        h = ident(rng)
        code = (f"import asyncio\n\n\nasync def {h}(urls: list[str], limit: int = {rng.choice([4, 8, 16])}) -> list[bytes]:\n    sem = asyncio.Semaphore(limit)\n    results: list[bytes] = [b\"\"] * len(urls)\n\n    async def one(i: int, url: str) -> None:\n        async with sem:\n            reader, writer = await asyncio.open_connection(url, 80)\n            writer.write(b\"GET / HTTP/1.0\\r\\n\\r\\n\")\n            await writer.drain()\n            results[i] = await reader.read()\n            writer.close()\n\n    await asyncio.gather(*(one(i, u) for i, u in enumerate(urls)))\n    return results\n")
        q, fence = f"Write an asyncio helper `{h}` that fetches many hosts concurrently with a semaphore.", "python"
    else:
        h = ident(rng)
        flag = rng.choice(["--limit", "--workers", "--timeout", "--batch"])
        code = (f"import argparse\nimport json\nimport sys\n\n\ndef {h}(argv: list[str] | None = None) -> int:\n    ap = argparse.ArgumentParser(description=\"{cls} tool\")\n    ap.add_argument(\"path\")\n    ap.add_argument(\"{flag}\", type=int, default={rng.randint(1, 64)})\n    ap.add_argument(\"--json\", action=\"store_true\")\n    args = ap.parse_args(argv)\n    with open(args.path, encoding=\"utf-8\") as f:\n        rows = [ln.rstrip(\"\\n\") for ln in f]\n    rows = rows[: args.{flag[2:]}]\n    if args.json:\n        json.dump(rows, sys.stdout, indent=2)\n    else:\n        print(\"\\n\".join(rows))\n    return 0\n\n\nif __name__ == \"__main__\":\n    raise SystemExit({h}())\n")
        q, fence = f"Write a small Python CLI `{h}` with a `{flag}` option and optional JSON output.", "python"
    return q, f"Here is a clean implementation:\n\n```{fence}\n{code}```\n\n{rng.choice(['Each accessor stays small and easy to test.', 'The types make invalid states hard to express.', 'It has no hidden global state.'])}", None


# ================================================================ code Q&A: tests, bug fixes, reviews
BUGS = [
    ("off-by-one in the loop bound", "for i in range(1, len(xs)):", "for i in range(len(xs)):"),
    ("mutable default argument", "def add(item, bucket=[]):", "def add(item, bucket=None):\n    bucket = [] if bucket is None else bucket"),
    ("integer division where float division was intended", "avg = total // n", "avg = total / n"),
    ("comparison with `is` instead of `==`", "if name is 'admin':", "if name == 'admin':"),
    ("missing `await` on a coroutine", "result = fetch(url)", "result = await fetch(url)"),
    ("iterating while mutating the list", "for x in xs:\n    if bad(x):\n        xs.remove(x)", "xs = [x for x in xs if not bad(x)]"),
    ("closing over the loop variable", "fns = [lambda: i for i in range(3)]", "fns = [lambda i=i: i for i in range(3)]"),
    ("swallowed exception hides the real failure", "except Exception:\n    pass", "except OSError as exc:\n    logger.error('read failed: %s', exc)\n    raise"),
]


def code_qa(rng: random.Random) -> tuple[str, str, str | None]:
    k = rng.randrange(3)
    if k == 0:
        f = ident(rng)
        a, b = rng.randint(1, 9), rng.randint(10, 99)
        tests = "\n\n".join(f"def test_{f}_{nm}() -> None:\n    assert {f}({inp}) == {out}" for nm, inp, out in
                            [("zero", "0", "0"), ("small", str(a), str(a * 2)), ("large", str(b), str(b * 2)), ("negative", f"-{a}", f"-{a * 2}")])
        q = f"Write pytest unit tests for `{f}(x)` that doubles an integer."
        ans = f"```python\nimport pytest\n\nfrom mymod import {f}\n\n\n{tests}\n\n\n@pytest.mark.parametrize(\"x\", range(-3, 4))\ndef test_{f}_is_even(x: int) -> None:\n    assert {f}(x) % 2 == 0\n```\n\nThe parametrized test checks the parity invariant over a small range."
        return q, ans, None
    if k == 1:
        why, bad, good = rng.choice(BUGS)
        q = f"This snippet misbehaves:\n\n```python\n{bad}\n```\n\nWhat is wrong and how do I fix it?"
        ans = f"The problem is {why}.\n\nBuggy version:\n\n```python\n{bad}\n```\n\nFixed version:\n\n```python\n{good}\n```\n\nAdd a regression test that exercises the edge case so it cannot silently return."
        return q, ans, f"Identify the bug category ({why}) then show the minimal fix."
    f = ident(rng)
    issues = rng.sample(["The function does too much; split parsing from validation.", "Errors are returned as strings; raise typed exceptions instead.",
                         "There is no timeout on the network call.", "The name `data` hides intent; prefer a domain term.", "Add type hints to the public signature.",
                         "The loop recomputes `len(xs)` on every iteration.", "A magic number should be a named constant.", "Docstring is missing the units of the argument."], 4)
    q = f"Review this function `{f}` and list concrete improvements."
    ans = f"Review of `{f}`:\n\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(issues)) + "\n\nNone of these change behavior, so they are safe to land in one small commit."
    return q, ans, None


# ================================================================ technical prose
TOPICS = {
    "TCP congestion control": ["Slow start doubles the congestion window every round trip until it reaches the slow-start threshold.",
                               "After that, additive increase grows the window by about one segment per round trip.", "A triple duplicate ACK signals loss and halves the window (multiplicative decrease).",
                               "Modern variants such as CUBIC and BBR replace the loss signal with a cubic growth curve or an explicit bandwidth-delay model."],
    "B-tree indexes": ["A B-tree keeps keys sorted inside wide nodes so that a lookup touches only a handful of disk pages.", "Inserts split a full node and push the median key up to the parent.",
                       "Because all leaves sit at the same depth, worst-case lookup cost stays logarithmic.", "Range scans follow the linked leaf level in B+ tree variants."],
    "virtual memory": ["Each process sees a private address space that the MMU maps to physical frames via page tables.", "A TLB caches recent translations; a miss walks the multi-level table.",
                       "Page faults load missing pages lazily and enable copy-on-write after fork.", "Huge pages reduce TLB pressure for large working sets."],
    "garbage collection": ["Tracing collectors mark everything reachable from roots and reclaim the rest.", "Generational collectors exploit the observation that most objects die young.",
                           "Concurrent collectors trade throughput for shorter pauses using write barriers.", "Reference counting frees objects immediately but needs cycle detection."],
    "transformer attention": ["Self-attention computes softmax(QK^T / sqrt(d)) V over all token pairs.", "Multi-head attention runs several projections in parallel and concatenates the results.",
                              "Causal masking prevents a token from attending to its future.", "KV caching stores past keys and values so decoding costs O(n) per token instead of O(n^2)."],
    "quantization": ["Weight-only INT4 quantization stores groups of weights with a shared scale and dequantizes on the fly.", "Rotations such as Hadamard transforms spread outliers before rounding.",
                     "Activation quantization needs calibration because activation ranges vary per input.", "Quantization-aware training learns scales jointly with the weights."],
    "compiler optimization": ["SSA form gives each value exactly one definition, which simplifies dataflow analysis.", "Inlining exposes constant propagation and dead code elimination opportunities.",
                              "Loop-invariant code motion hoists computations that do not change across iterations.", "Vectorization maps scalar loops to SIMD instructions when dependencies allow."],
    "database transactions": ["ACID guarantees atomicity, consistency, isolation and durability.", "Write-ahead logging records changes before they reach the data pages, enabling crash recovery.",
                              "MVCC lets readers see a consistent snapshot without blocking writers.", "Serializable isolation can be implemented with locks or with optimistic validation."],
    "consensus protocols": ["Raft elects a leader per term and replicates a log to followers.", "A log entry is committed once a majority of nodes have stored it.",
                            "Leader election timeouts are randomized to avoid split votes.", "Membership changes use joint consensus so two majorities never disagree."],
    "cache coherence": ["MESI tracks each cache line as Modified, Exclusive, Shared or Invalid.", "Snooping buses broadcast invalidations; directories scale better by tracking sharers.",
                        "False sharing happens when unrelated variables share a cache line and ping-pong between cores.", "Padding hot fields to 64 bytes avoids it."],
    "DNS resolution": ["A stub resolver asks a recursive resolver, which walks root, TLD and authoritative servers.", "Answers carry a TTL that bounds how long caches may reuse them.",
                       "Negative caching remembers NXDOMAIN responses.", "DNSSEC signs records so resolvers can verify authenticity."],
    "GPU memory hierarchy": ["Registers are fastest and private to each thread.", "Threadgroup (shared) memory is a software-managed scratchpad for cooperative tiles.",
                             "Global memory is large but high latency, so coalesced access matters.", "Occupancy is limited by registers and threadgroup memory per block."],
    "hash tables": ["Open addressing stores entries in the table itself and probes on collision.", "Chaining keeps a list per bucket and tolerates load factors above one.",
                    "Robin Hood hashing reduces probe-length variance by stealing slots from rich entries.", "Resizing rehashes every key and amortizes to O(1) per insert."],
    "log-structured storage": ["LSM trees buffer writes in a memtable and flush sorted runs to disk.", "Compaction merges runs to bound read amplification.",
                               "Bloom filters skip runs that cannot contain a key.", "Write amplification is the price of sequential-only writes."],
    "speculative decoding": ["A small drafter proposes several tokens that the large model verifies in one batched pass.", "Accepted tokens are exactly those the target would have produced.",
                             "Expected speedup depends on the acceptance rate and the draft cost.", "Tree drafts verify multiple candidates per position to raise acceptance."],
    "rate limiting": ["A token bucket refills at a fixed rate and permits bursts up to its capacity.", "A sliding window counter smooths the boundary effects of fixed windows.",
                      "Distributed limiters need a shared store or approximate local budgets.", "Return `429` with a `Retry-After` header so clients can back off."],
    "RAID levels": ["RAID 0 stripes data for speed without redundancy.", "RAID 1 mirrors blocks across two disks.", "RAID 5 distributes parity so any single disk can fail.",
                    "RAID 6 adds a second parity block to tolerate two failures at higher write cost."],
    "public key cryptography": ["RSA relies on the hardness of factoring the product of two large primes.", "Elliptic-curve schemes reach the same security with much smaller keys.",
                                "Key exchange derives a shared secret; signatures prove origin.", "Forward secrecy uses ephemeral keys so past sessions stay safe if long-term keys leak."],
    "scheduling": ["Round robin gives each task a fixed quantum.", "Completely fair schedulers track virtual runtime and pick the smallest.", "Priority inversion occurs when a low-priority task holds a lock needed by a high-priority one.",
                   "Priority inheritance temporarily boosts the lock holder."],
    "numerical stability": ["Floating-point addition is not associative, so summation order changes the result.", "Kahan summation compensates the lost low-order bits.",
                            "Subtracting nearly equal numbers causes catastrophic cancellation.", "Softmax subtracts the maximum logit before exponentiating to avoid overflow."],
}
DEPTH_INTRO = ["Here is a short overview of {t}.", "Let's go through {t} step by step.", "A practical explanation of {t} for an engineer:", "Deep dive: {t}, with the mechanism and the trade-offs."]
DEPTH_OUTRO = ["In practice, measure before tuning.", "The details matter most at the edges of the workload.", "Every design here is a trade-off between latency, throughput and complexity.", "That is the core idea; the rest is engineering."]


def tech_qa(rng: random.Random) -> tuple[str, str, str | None]:
    t = rng.choice(sorted(TOPICS))
    facts = TOPICS[t][:]
    rng.shuffle(facts)
    facts = facts[: rng.randint(2, len(facts))]
    style = rng.randrange(3)
    intro = rng.choice(DEPTH_INTRO).format(t=t)
    if style == 0:
        body = " ".join(facts)
    elif style == 1:
        body = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(facts))
    else:
        body = "\n".join(f"- **{s.split(' ')[0]}** {' '.join(s.split(' ')[1:])}" for s in facts)
    q = rng.choice([f"Explain {t}.", f"How does {t} work?", f"Give me a concise primer on {t}.", f"What should an engineer know about {t}?"])
    return q, f"{intro}\n\n{body}\n\n{rng.choice(DEPTH_OUTRO)}", f"Audience: engineer. Cover the key mechanism of {t} and one trade-off."


# ================================================================ JSON / tools / configs
def json_tool(rng: random.Random) -> tuple[str, str, str | None]:
    k = rng.randrange(7)
    if k == 0:
        recs = [{"id": i, "user": rng.choice(NAMES).lower(), "status": rng.choice(["ok", "retry", "failed"]), "latency_ms": rng.randint(3, 900),
                 "region": rng.choice(["eu-west", "us-east", "ap-south", "sa-east"])} for i in range(rng.randint(4, 9))]
        return "Return a JSON array of recent API calls with id, user, status, latency_ms and region.", "```json\n" + json.dumps(recs, indent=2) + "\n```", None
    if k == 1:
        city = rng.choice(["Oslo", "Lagos", "Quito", "Osaka", "Perth", "Cairo", "Lima", "Hanoi", "Turin"])
        call = {"name": "get_weather", "arguments": {"city": city, "unit": rng.choice(["celsius", "fahrenheit"])}}
        resp = {"temp": rng.randint(-5, 38), "condition": rng.choice(["clear", "rain", "cloudy", "windy"])}
        return (f"What is the weather like in {city} right now?",
                "<tool_call>\n" + json.dumps(call) + "\n</tool_call>\n\n<tool_response>\n" + json.dumps(resp) + "\n</tool_response>\n\n"
                f"It is currently {resp['condition']} in {city} at {resp['temp']} degrees.", f"I need live data for {city}, so I should call get_weather instead of guessing.")
    if k == 2:
        props = {}
        for n, t in rng.sample(FIELDS, rng.randint(3, 6)):
            props[n] = {"type": {"int": "integer", "str": "string", "float": "number", "bool": "boolean"}[t]}
            if t == "int":
                props[n].update({"minimum": 0, "maximum": rng.choice([100, 65535, 1_000_000])})
        sc = {"type": "object", "required": list(props)[: rng.randint(1, 3)], "properties": props, "additionalProperties": False}
        return "Give me a JSON schema for a config object.", "```json\n" + json.dumps(sc, indent=2) + "\n```\n\nNumeric fields are bounded to sane ranges.", None
    if k == 3:
        res = rng.choice(["users", "orders", "devices", "reports", "jobs"])
        spec = {"openapi": "3.0.3", "info": {"title": f"{res.capitalize()} API", "version": f"1.{rng.randint(0, 9)}.0"},
                "paths": {f"/{res}": {"get": {"summary": f"List {res}", "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer", "default": rng.choice([20, 50, 100])}}],
                                              "responses": {"200": {"description": "OK"}}}},
                          f"/{res}/{{id}}": {"delete": {"summary": f"Delete one of {res}", "responses": {"204": {"description": "Deleted"}, "404": {"description": "Not found"}}}}}}
        return f"Sketch an OpenAPI 3 spec for a `{res}` resource with list and delete.", "```json\n" + json.dumps(spec, indent=2) + "\n```", None
    if k == 4:
        svc, port, rep = ident(rng).replace("_", "-"), rng.choice([3000, 8080, 9090, 5432, 6379]), rng.randint(1, 6)
        if rng.random() < 0.5:
            y = f"service: {svc}\nreplicas: {rep}\nport: {port}\nhealth:\n  path: /healthz\n  interval_s: {rng.choice([5, 10, 30])}\nresources:\n  cpu: \"{rng.choice([250, 500, 1000])}m\"\n  memory: \"{rng.choice([256, 512, 1024])}Mi\"\nenv:\n  - name: LOG_LEVEL\n    value: {rng.choice(['info', 'debug', 'warn'])}\n"
            return f"Write a YAML deployment config for service {svc}.", f"```yaml\n{y}```", None
        tm = f"[service]\nname = \"{svc}\"\nreplicas = {rep}\nport = {port}\n\n[health]\npath = \"/healthz\"\ninterval_s = {rng.choice([5, 10, 30])}\n\n[resources]\ncpu_millis = {rng.choice([250, 500, 1000])}\nmemory_mib = {rng.choice([256, 512, 1024])}\n"
        return f"Write a TOML config for service {svc}.", f"```toml\n{tm}```", None
    if k == 5:
        tbl = rng.choice(["orders", "events", "jobs", "sessions"])
        rows = [(rng.choice(["eu", "us", "ap"]), rng.randint(10, 999), round(rng.uniform(1, 99), 2)) for _ in range(rng.randint(3, 7))]
        sql = f"SELECT region, COUNT(*) AS n, ROUND(AVG(amount), 2) AS avg_amount\nFROM {tbl}\nGROUP BY region\nORDER BY n DESC;"
        tab = "| region | n | avg_amount |\n|--------|---|------------|\n" + "\n".join(f"| {r} | {n} | {a} |" for r, n, a in rows)
        return f"Query average amount per region in `{tbl}` and show an example result.", f"```sql\n{sql}\n```\n\nExample output:\n\n{tab}", None
    steps = []
    for i in range(rng.randint(2, 3)):
        fn = rng.choice(["search_docs", "read_file", "run_tests", "list_dir", "query_db"])
        arg = {"query": rng.choice(WORDS)} if fn in ("search_docs", "query_db") else {"path": f"src/{rng.choice(WORDS)}.py"}
        steps.append(f"<tool_call>\n{json.dumps({'name': fn, 'arguments': arg})}\n</tool_call>\n\n<tool_response>\n{json.dumps({'ok': True, 'items': rng.randint(1, 20)})}\n</tool_response>")
    return "Investigate why the nightly job is slow and report back.", "\n\n".join(steps) + "\n\nSummary: each lookup succeeded; the slowest stage is the one with the most items.", "Plan the lookups first, call tools in order, then summarize the findings."


# ================================================================ logs / structured repetition
def logs(rng: random.Random) -> tuple[str, str, str | None]:
    mode = rng.randrange(5)
    if mode == 0:
        t0 = rng.randint(1_700_000_000, 1_790_000_000)
        lines = [f"{t0 + i * rng.randint(1, 9)} {rng.choice(['INFO ', 'INFO ', 'WARN '])} worker-{i % rng.randint(2, 6)} request id={rng.randint(1000, 9999)} path=/v1/{rng.choice(WORDS)}/{rng.randint(1, 50)} status={rng.choice([200, 200, 200, 404, 500])} took={rng.randint(2, 400)}ms"
                 for i in range(rng.randint(12, 40))]
        return "Show a sample of the service access log.", "```\n" + "\n".join(lines) + "\n```", None
    if mode == 1:
        names = rng.sample(WORDS, rng.randint(4, 8))
        code = "\n".join(f"    {n.upper()}_ENABLED = os.environ.get(\"{n.upper()}_ENABLED\", \"0\") == \"1\"\n    {n.upper()}_TIMEOUT = float(os.environ.get(\"{n.upper()}_TIMEOUT\", \"{rng.randint(5, 90)}\"))" for n in names)
        return "Generate the settings block that reads feature flags and timeouts from the environment.", f"```python\nimport os\n\n\nclass Settings:\n{code}\n```", None
    if mode == 2:
        rows = "\n".join(f"| {i} | node-{i:02d} | {rng.choice(['ready', 'ready', 'draining', 'cordoned'])} | {rng.randint(5, 99)}% | {rng.randint(1, 64)} GiB |" for i in range(1, rng.randint(8, 24)))
        return "Print the cluster status table.", "| # | node | state | cpu | mem |\n|---|------|-------|-----|-----|\n" + rows, None
    if mode == 3:
        mult = rng.choice([3, 5, 7, 11])
        nums = ", ".join(str(i * mult) for i in range(1, rng.randint(20, 50)))
        items = "\n".join(f"- Step {i}: run `make target-{i}` and confirm the output ends with `OK`." for i in range(1, rng.randint(8, 20)))
        return "List the build steps and a few multiples.", f"{items}\n\nMultiples of {mult}: {nums}\n", None
    lines = [f"[{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}] {rng.choice(['ERROR', 'WARN', 'INFO'])} {rng.choice(WORDS)}.{rng.choice(VERBS)}: {rng.choice(['timeout after', 'retrying in', 'completed in', 'queue depth'])} {rng.randint(1, 5000)}ms"
             for _ in range(rng.randint(10, 30))]
    return "Summarize what this log excerpt shows.", "Excerpt:\n\n```\n" + "\n".join(lines) + "\n```\n\nMost entries are routine; the ERROR lines cluster around timeouts and deserve a closer look.", None


# ================================================================ repo source / prose
LANG = {".cpp": "cpp", ".hpp": "cpp", ".mm": "objective-c++", ".metal": "metal", ".py": "python", ".h": "cpp", ".md": "markdown"}
CODE_ASKS = ["Show part {k} of `{rel}` and keep the comments.", "Explain what part {k} of `{rel}` does.", "Audit part {k} of `{rel}` for bugs.",
             "Refactor part {k} of `{rel}` for readability and show the result.", "Document part {k} of `{rel}` as API notes.",
             "Trace the control flow through part {k} of `{rel}`."]
PROSE_ASKS = ["Write up the design notes for section {k} of {stem}.", "Summarize section {k} of {stem} for a new contributor.",
              "Rewrite section {k} of {stem} as a checklist.", "Document the decisions in section {k} of {stem}."]


def repo_chunks(globs: list[str], chunk_chars: int) -> list[tuple[str, list[str]]]:
    """Return ``[(relpath, [chunk, ...])]``; ``tools/eval`` is never read and any chunk mentioning it is dropped."""
    out = []
    for pat in globs:
        for p in sorted(REPO.glob(pat)):
            rel = p.relative_to(REPO).as_posix()
            if rel.startswith(LEAK) or not p.is_file():
                continue
            try:
                lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
            except Exception:
                continue
            chunks, cur = [], ""
            for ln in lines:
                cur += ln
                if len(cur) >= chunk_chars:
                    chunks.append(cur)
                    cur = ""
            if len(cur) > chunk_chars // 2:
                chunks.append(cur)
            chunks = [c for c in chunks if LEAK not in c]
            if chunks:
                out.append((rel, chunks))
    return out


def shard_repo(rng: random.Random, files: list[tuple[str, list[str]]], prose: bool, used: set[tuple[str, int, int]]) -> str | None:
    target = pick_len(rng)
    for _ in range(20):
        rel, chunks = rng.choice(files)
        n = max(1, min(len(chunks), round(target / max(len(chunks[0]), 1))))
        k0 = rng.randrange(0, len(chunks) - n + 1)
        key = (rel, k0, n)
        if key in used:
            continue
        used.add(key)
        txt = "".join(chunks[k0 : k0 + n])
        if prose:
            ask = rng.choice(PROSE_ASKS).format(k=k0 + 1, stem=Path(rel).stem.replace("-", " ").replace("_", " "))
            return chat(ask, txt, rng=rng)
        lang = LANG.get(Path(rel).suffix, "text")
        ask = rng.choice(CODE_ASKS).format(k=k0 + 1, rel=rel)
        return chat(ask, f"Here is part {k0 + 1} of `{rel}`:\n\n```{lang}\n{txt}```", rng=rng)
    return None


# ================================================================ main
def build(scale: float, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    code_files = repo_chunks(["src/**/*.cpp", "src/**/*.hpp", "src/**/*.mm", "shaders/**/*.metal", "tools/train/**/*.py",
                              "tools/packers/**/*.py", "tools/common/*.py"], 1300)
    prose_files = repo_chunks(["docs/plans/*.md", "README.md", "AGENTS.md"], 1500)
    print(f"repo code files={len(code_files)} prose files={len(prose_files)}")
    n = lambda base: max(1, int(round(base * scale)))  # noqa: E731
    seen: set[str] = set()
    used: set[tuple[str, int, int]] = set()
    shards: list[tuple[str, str]] = []

    def add(kind: str, make) -> None:
        for _ in range(30):
            s = make()
            if s and s not in seen:
                seen.add(s)
                shards.append((kind, s))
                return

    plan = [("math", 72, lambda: multi_turn(rng, math_problem, pick_len(rng))),
            ("algos", 28, lambda: multi_turn(rng, algo_python, pick_len(rng))),
            ("algos", 28, lambda: multi_turn(rng, algo_native, pick_len(rng))),
            ("codegen", 40, lambda: multi_turn(rng, codegen, pick_len(rng))),
            ("code_qa", 32, lambda: multi_turn(rng, code_qa, pick_len(rng))),
            ("tech_qa", 40, lambda: multi_turn(rng, tech_qa, pick_len(rng))),
            ("json_tool", 44, lambda: multi_turn(rng, json_tool, pick_len(rng))),
            ("logs", 32, lambda: multi_turn(rng, logs, pick_len(rng)))]
    if code_files:
        plan.append(("repo_code", 64, lambda: shard_repo(rng, code_files, False, used)))
    if prose_files:
        plan.append(("repo_prose", 40, lambda: shard_repo(rng, prose_files, True, used)))
    for kind, base, make in plan:
        for _ in range(n(base)):
            add(kind, make)
    rng.shuffle(shards)
    return shards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="linear prompt-count multiplier (1.0 ~ 420 prompts, ~350K tokens)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    shards = build(args.scale, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for kind, text in shards:
            f.write(json.dumps({"prompt": text, "kind": kind}, ensure_ascii=False) + "\n")
    chars = sum(len(t) for _, t in shards)
    print(f"wrote {len(shards)} prompts, {chars} chars (~{chars // 3.6:.0f} tokens) -> {out}")
    print(dict(Counter(k for k, _ in shards)))


if __name__ == "__main__":
    main()
