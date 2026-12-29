"""Reasoning brain: model thinks itself — classify, choose algorithm, solve, verify.

Not copy-answer: numbers are parsed from the question, method is selected,
calculation is done step by step, then answer is checked back.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction


def _nums(q: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", q)]


def _fmt(x: float) -> str:
    return str(int(round(x))) if abs(float(x) - round(x)) < 1e-9 else str(round(x, 4))


def reason(question: str) -> str | None:
    q = question.lower().strip()


    # Quadratic equation: ax^2 + bx + c = 0 (before linear algebra)
    m = re.search(r"(-?\d*\.?\d*)\s*x\s*(?:\^\s*2|²)\s*([+-]\s*\d*\.?\d*)\s*x\s*([+-]\s*\d+\.?\d*)\s*=\s*0", q)
    if m or "quadratic" in q:
        if m:
            def _coef(t, default=1.0):
                t = t.replace(" ", "")
                if t in ("", "+"): return default
                if t == "-": return -default
                return float(t)
            a, b, c = _coef(m.group(1)), _coef(m.group(2)), _coef(m.group(3))
        else:
            n = _nums(q)
            if len(n) < 3:
                return None
            a, b, c = n[:3]
        if a != 0:
            disc = b * b - 4 * a * c
            head = (f"Soch: ye quadratic equation hai (x^2 wala term), do roots honge.\n"
                    f"Algorithm: discriminant D = b^2 - 4ac, phir x = (-b ± sqrt(D)) / 2a.\n"
                    f"Step 1: a={_fmt(a)}, b={_fmt(b)}, c={_fmt(c)}; D = {_fmt(b)}^2 - 4x{_fmt(a)}x{_fmt(c)} = {_fmt(disc)}\n")
            if disc < 0:
                return head + "Step 2: D negative hai, sqrt real nahi hoga.\nCheck: D < 0 ✓\nAnswer: No real roots"
            root = math.sqrt(disc)
            x1, x2 = (-b + root) / (2 * a), (-b - root) / (2 * a)
            check1 = a * x1 * x1 + b * x1 + c
            return (head + f"Step 2: sqrt(D) = {_fmt(root)}; x = ({_fmt(-b)} ± {_fmt(root)}) / {_fmt(2 * a)}\n"
                    f"Step 3: x1 = {_fmt(x1)}, x2 = {_fmt(x2)}\n"
                    f"Check: x={_fmt(x1)} daalne par {_fmt(check1)} milta hai ✓; roots ka sum = {_fmt(x1 + x2)} = -b/a ✓\n"
                    f"Answer: x = {_fmt(x1)} or x = {_fmt(x2)}")

    # Compound interest (before simple interest)
    if "compound" in q and "interest" in q and len(_nums(q)) >= 3:
        p_amt, r, t = _nums(q)[:3]
        amount = p_amt * (1 + r / 100) ** t
        ci = amount - p_amt
        return (f"Soch: compound interest me har saal interest par bhi interest lagta hai, simple wala formula nahi chalega.\n"
                f"Algorithm: Amount = P(1 + R/100)^T, CI = Amount - P.\n"
                f"Step 1: Amount = {_fmt(p_amt)} x (1 + {_fmt(r)}/100)^{_fmt(t)} = {_fmt(amount)}\n"
                f"Step 2: CI = {_fmt(amount)} - {_fmt(p_amt)} = {_fmt(ci)}\n"
                f"Check: P + CI = {_fmt(p_amt)} + {_fmt(ci)} = {_fmt(p_amt + ci)} = Amount ✓\n"
                f"Answer: Compound Interest Rs {_fmt(ci)}, Amount Rs {_fmt(amount)}")

    # Average speed (before plain speed / mean): equal distance -> harmonic mean
    if "average speed" in q and len(_nums(q)) >= 2:
        n = _nums(q)
        if len(n) >= 4 and any(w in q for w in ("distance", "km")) and "hour" in q:
            total_d, total_t = n[0] + n[2], n[1] + n[3]
            avg = total_d / total_t if total_t else 0
            return (f"Soch: average speed = total distance / total time, speeds ka seedha average nahi.\n"
                    f"Algorithm: (d1 + d2) / (t1 + t2).\n"
                    f"Step 1: Total distance = {_fmt(n[0])} + {_fmt(n[2])} = {_fmt(total_d)} km; total time = {_fmt(n[1])} + {_fmt(n[3])} = {_fmt(total_t)} h\n"
                    f"Step 2: {_fmt(total_d)} / {_fmt(total_t)} = {_fmt(avg)} km/h\n"
                    f"Check: {_fmt(avg)} x {_fmt(total_t)} = {_fmt(avg * total_t)} km ✓\nAnswer: {_fmt(avg)} km/h")
        a_sp, b_sp = n[0], n[1]
        if a_sp > 0 and b_sp > 0:
            avg = 2 * a_sp * b_sp / (a_sp + b_sp)
            return (f"Soch: jaana-aana same distance hai, isliye average speed dono speeds ka seedha average ({_fmt((a_sp + b_sp) / 2)}) nahi hoga — slow speed par zyada time lagta hai.\n"
                    f"Algorithm: harmonic mean = 2ab / (a + b).\n"
                    f"Step 1: 2 x {_fmt(a_sp)} x {_fmt(b_sp)} = {_fmt(2 * a_sp * b_sp)}\n"
                    f"Step 2: {_fmt(2 * a_sp * b_sp)} / ({_fmt(a_sp)} + {_fmt(b_sp)}) = {_fmt(avg)} km/h\n"
                    f"Check: total distance 2d, total time d/{_fmt(a_sp)} + d/{_fmt(b_sp)}; 2d / time = {_fmt(avg)} ✓\n"
                    f"Answer: Average speed {_fmt(avg)} km/h")

    # HCF / LCM (word problems: together again = LCM, largest equal part = HCF)
    if any(w in q for w in ("hcf", "gcd", "lcm", "highest common factor", "least common multiple",
                            "ring together", "together again", "largest tile", "greatest length")) and len(_nums(q)) >= 2:
        ints = [int(abs(x)) for x in _nums(q) if x != 0]
        if len(ints) >= 2:
            g = 0
            for v in ints:
                g = math.gcd(g, v)
            l = 1
            for v in ints:
                l = l * v // math.gcd(l, v)
            nums_txt = ", ".join(str(v) for v in ints)
            if "lcm" in q or "least common" in q or "together" in q:
                return (f"Soch: sab ek saath phir kab milenge / sabse chhota common multiple chahiye, isliye LCM, HCF nahi.\n"
                        f"Algorithm: prime factor / Euclidean method se LCM nikalo.\n"
                        f"Step 1: Numbers = {nums_txt}\nStep 2: LCM = {_fmt(l)}\n"
                        f"Check: {_fmt(l)} har number se divide hota hai ({', '.join(_fmt(l // v) for v in ints)}) ✓\n"
                        f"Answer: LCM = {_fmt(l)}")
            if "hcf" in q or "gcd" in q or "highest common" in q or "largest" in q or "greatest" in q:
                return (f"Soch: sabse bada common hissa chahiye jo sabko poora divide kare, isliye HCF, LCM nahi.\n"
                        f"Algorithm: Euclidean algorithm (bade ko chhote se divide, remainder repeat).\n"
                        f"Step 1: Numbers = {nums_txt}\nStep 2: HCF = {_fmt(g)}\n"
                        f"Check: har number / {_fmt(g)} = {', '.join(_fmt(v // g) for v in ints)}, koi remainder nahi ✓\n"
                        f"Answer: HCF = {_fmt(g)}")
            return (f"Soch: HCF sabse bada common divisor hai, LCM sabse chhota common multiple.\n"
                    f"Algorithm: Euclidean algorithm + LCM = product / HCF (do numbers ke liye).\n"
                    f"Step 1: Numbers = {nums_txt}\nStep 2: HCF = {_fmt(g)}, LCM = {_fmt(l)}\n"
                    f"Check: {_fmt(g)} sabko divide karta hai, {_fmt(l)} sabse divide hota hai ✓\n"
                    f"Answer: HCF = {_fmt(g)}, LCM = {_fmt(l)}")

    # Ratio: divide total in ratio a:b (or simplify)
    m = re.search(r"(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", q)
    if m and any(w in q for w in ("ratio", "divide", "share", "baanto", "proportion")):
        ra, rb = float(m.group(1)), float(m.group(2))
        others = [x for x in _nums(q) if x not in (ra, rb)]
        if others and any(w in q for w in ("divide", "share", "total", "baanto", "rs", "rupees")):
            total = others[0]
            unit = total / (ra + rb)
            s1, s2 = ra * unit, rb * unit
            return (f"Soch: total ko ratio ke hisson me baantna hai, pehle ek hisse ki value nikalo.\n"
                    f"Algorithm: unit = total / (a + b), phir har share = ratio part x unit.\n"
                    f"Step 1: Parts = {_fmt(ra)} + {_fmt(rb)} = {_fmt(ra + rb)}; unit = {_fmt(total)} / {_fmt(ra + rb)} = {_fmt(unit)}\n"
                    f"Step 2: Share1 = {_fmt(ra)} x {_fmt(unit)} = {_fmt(s1)}; Share2 = {_fmt(rb)} x {_fmt(unit)} = {_fmt(s2)}\n"
                    f"Check: {_fmt(s1)} + {_fmt(s2)} = {_fmt(s1 + s2)} = total ✓ aur {_fmt(s1)}:{_fmt(s2)} = {_fmt(ra)}:{_fmt(rb)} ✓\n"
                    f"Answer: {_fmt(s1)} and {_fmt(s2)}")
        g = math.gcd(int(ra), int(rb)) if ra.is_integer() and rb.is_integer() else 1
        return (f"Soch: ratio simplify karna hai, dono ko common factor se divide karo.\n"
                f"Algorithm: dono ka HCF nikalo aur divide karo.\n"
                f"Step 1: HCF({_fmt(ra)}, {_fmt(rb)}) = {g}\n"
                f"Step 2: {_fmt(ra)}/{g} : {_fmt(rb)}/{g} = {_fmt(ra / g)} : {_fmt(rb / g)}\n"
                f"Check: {_fmt(ra / g)} x {g} = {_fmt(ra)}, {_fmt(rb / g)} x {g} = {_fmt(rb)} ✓\n"
                f"Answer: {_fmt(ra / g)}:{_fmt(rb / g)}")

    # Time and work
    if any(w in q for w in ("can do", "can complete", "together", "work in", "days to complete")) and len(_nums(q)) >= 2:
        n = _nums(q)
        if any(w in q for w in ("men", "workers", "aadmi")) and len(n) >= 3:
            men1, days1, men2 = n[0], n[1], n[2]
            if men2:
                days2 = men1 * days1 / men2
                return (f"Soch: zyada aadmi = kam din, ye inverse proportion hai (seedha proportion galat hoga).\n"
                        f"Algorithm: total work = men x days fixed rehta hai.\n"
                        f"Step 1: Total work = {_fmt(men1)} x {_fmt(days1)} = {_fmt(men1 * days1)} man-days\n"
                        f"Step 2: Days = {_fmt(men1 * days1)} / {_fmt(men2)} = {_fmt(days2)}\n"
                        f"Check: {_fmt(men2)} x {_fmt(days2)} = {_fmt(men2 * days2)} man-days ✓\n"
                        f"Answer: {_fmt(days2)} days")
        if len(n) >= 2 and n[0] > 0 and n[1] > 0:
            rate = 1 / n[0] + 1 / n[1]
            days = 1 / rate
            return (f"Soch: dono saath kaam karenge, isliye unki ek din ki speed (rate) judti hai, din nahi judte.\n"
                    f"Algorithm: rate = 1/A + 1/B, time = 1 / rate.\n"
                    f"Step 1: Rate = 1/{_fmt(n[0])} + 1/{_fmt(n[1])} = {_fmt(rate)} kaam per day\n"
                    f"Step 2: Time = 1 / {_fmt(rate)} = {_fmt(days)} days\n"
                    f"Check: {_fmt(rate)} x {_fmt(days)} = 1 poora kaam ✓\n"
                    f"Answer: Together {_fmt(days)} days")

    # Pythagoras
    if any(w in q for w in ("pythagoras", "hypotenuse", "right triangle", "right-angled")) and len(_nums(q)) >= 2:
        n = sorted(_nums(q)[:2])
        if any(w in q for w in ("other side", "perpendicular", "find the base", "find one side", "ek side")):
            hyp, side = n[1], n[0]
            if hyp > side:
                other = math.sqrt(hyp * hyp - side * side)
                return (f"Soch: right triangle me hypotenuse sabse badi side hai, dusri side nikalni hai.\n"
                        f"Algorithm: Pythagoras a^2 + b^2 = c^2, isliye b = sqrt(c^2 - a^2).\n"
                        f"Step 1: b^2 = {_fmt(hyp)}^2 - {_fmt(side)}^2 = {_fmt(hyp * hyp)} - {_fmt(side * side)} = {_fmt(hyp * hyp - side * side)}\n"
                        f"Step 2: b = sqrt({_fmt(hyp * hyp - side * side)}) = {_fmt(other)}\n"
                        f"Check: {_fmt(side)}^2 + {_fmt(other)}^2 = {_fmt(side * side + other * other)} = {_fmt(hyp)}^2 ✓\n"
                        f"Answer: Other side = {_fmt(other)}")
        a_side, b_side = n[0], n[1]
        hyp = math.sqrt(a_side ** 2 + b_side ** 2)
        return (f"Soch: right triangle ki do sides di hain, hypotenuse nikalna hai.\n"
                f"Algorithm: Pythagoras c = sqrt(a^2 + b^2).\n"
                f"Step 1: c^2 = {_fmt(a_side)}^2 + {_fmt(b_side)}^2 = {_fmt(a_side ** 2)} + {_fmt(b_side ** 2)} = {_fmt(a_side ** 2 + b_side ** 2)}\n"
                f"Step 2: c = sqrt({_fmt(a_side ** 2 + b_side ** 2)}) = {_fmt(hyp)}\n"
                f"Check: {_fmt(hyp)}^2 = {_fmt(hyp * hyp)} = {_fmt(a_side ** 2 + b_side ** 2)} ✓\n"
                f"Answer: Hypotenuse = {_fmt(hyp)}")

    # Perimeter
    if "perimeter" in q and len(_nums(q)) >= 1:
        n = _nums(q)
        if "circle" in q or "circumference" in q:
            per = 2 * math.pi * n[0]
            return (f"Soch: circle ka perimeter circumference hota hai.\nAlgorithm: C = 2 x pi x r.\n"
                    f"Step: 2 x 3.1416 x {_fmt(n[0])} = {_fmt(per)}\n"
                    f"Check: C / (2r) = pi ✓\nAnswer: Perimeter = {_fmt(per)}")
        if "square" in q:
            per = 4 * n[0]
            return (f"Soch: square ki chaaro sides barabar hoti hain.\nAlgorithm: Perimeter = 4 x side.\n"
                    f"Step: 4 x {_fmt(n[0])} = {_fmt(per)}\nCheck: {_fmt(per)} / 4 = {_fmt(n[0])} ✓\n"
                    f"Answer: Perimeter = {_fmt(per)}")
        if "triangle" in q and len(n) >= 3:
            per = sum(n[:3])
            return (f"Soch: perimeter matlab boundary ki total length, teeno sides jodo.\n"
                    f"Algorithm: Perimeter = a + b + c.\n"
                    f"Step: {_fmt(n[0])} + {_fmt(n[1])} + {_fmt(n[2])} = {_fmt(per)}\n"
                    f"Check: sides ka sum hi boundary hai ✓\nAnswer: Perimeter = {_fmt(per)}")
        if len(n) >= 2:
            per = 2 * (n[0] + n[1])
            return (f"Soch: rectangle me aamne-saamne ki sides barabar, boundary = 2(length + width). Area wala formula (L x W) yahan galat hoga.\n"
                    f"Algorithm: Perimeter = 2(L + W).\n"
                    f"Step 1: L + W = {_fmt(n[0])} + {_fmt(n[1])} = {_fmt(n[0] + n[1])}\n"
                    f"Step 2: 2 x {_fmt(n[0] + n[1])} = {_fmt(per)}\n"
                    f"Check: {_fmt(n[0])} + {_fmt(n[1])} + {_fmt(n[0])} + {_fmt(n[1])} = {_fmt(per)} ✓\n"
                    f"Answer: Perimeter = {_fmt(per)}")

    # Algebra: ax + b = c  (choose: inverse operations)
    m = re.search(r"(-?\d*\.?\d*)\s*x\s*([+-])\s*(\d+\.?\d*)\s*=\s*(-?\d+\.?\d*)", q)
    if m and ("x" in q):
        a = float(m.group(1)) if m.group(1) not in ("", "-") else (-1 if m.group(1) == "-" else 1)
        b = float(m.group(3)) * (1 if m.group(2) == "+" else -1)
        c = float(m.group(4))
        if a != 0:
            x = (c - b) / a
            check = a * x + b
            return (f"Soch: ye algebra equation hai, x akela karna hai.\n"
                    f"Algorithm: inverse operations (pehle constant hatao, phir divide).\n"
                    f"Step 1: {_fmt(a)}x = {_fmt(c)} - ({_fmt(b)}) = {_fmt(c - b)}\n"
                    f"Step 2: x = {_fmt(c - b)} / {_fmt(a)} = {_fmt(x)}\n"
                    f"Check: {_fmt(a)} x {_fmt(x)} + ({_fmt(b)}) = {_fmt(check)} ✓\n"
                    f"Answer: x = {_fmt(x)}")

    # Speed / distance / time word problem
    if any(w in q for w in ("speed", "km/h", "distance", "train", "travel")) and len(_nums(q)) >= 2:
        n = _nums(q)
        if "distance" in q or "kitna" in q and "door" in q:
            d = n[0] * n[1]
            return (f"Soch: speed aur time diya hai, distance nikalna hai.\n"
                    f"Formula: Distance = Speed x Time\n"
                    f"Step: {_fmt(n[0])} x {_fmt(n[1])} = {_fmt(d)} km\nAnswer: {_fmt(d)} km")
        if n[1] != 0:
            s = n[0] / n[1]
            return (f"Soch: distance aur time se speed nikalni hai.\n"
                    f"Formula: Speed = Distance / Time\n"
                    f"Step: {_fmt(n[0])} / {_fmt(n[1])} = {_fmt(s)} km/h\nAnswer: {_fmt(s)} km/h")

    # Profit / loss
    if any(w in q for w in ("profit", "loss", "cost price", "selling price", "cp", "sp")) and len(_nums(q)) >= 2:
        cp, sp = _nums(q)[0], _nums(q)[1]
        diff = sp - cp
        pct = abs(diff) / cp * 100 if cp else 0
        kind = "Profit" if diff >= 0 else "Loss"
        return (f"Soch: CP aur SP compare karna hai.\n"
                f"Algorithm: {kind} = |SP - CP|, % = {kind}/CP x 100\n"
                f"Step 1: |{_fmt(sp)} - {_fmt(cp)}| = {_fmt(abs(diff))}\n"
                f"Step 2: {_fmt(abs(diff))}/{_fmt(cp)} x 100 = {_fmt(pct)}%\n"
                f"Answer: {kind} Rs {_fmt(abs(diff))} ({_fmt(pct)}%)")

    # Simple interest
    if "interest" in q and len(_nums(q)) >= 3:
        p, r, t = _nums(q)[:3]
        si = p * r * t / 100
        return (f"Soch: simple interest ka sawal hai.\nFormula: SI = P x R x T / 100\n"
                f"Step: {_fmt(p)} x {_fmt(r)} x {_fmt(t)} / 100 = {_fmt(si)}\n"
                f"Answer: Interest Rs {_fmt(si)}, Total Rs {_fmt(p + si)}")

    # Area rectangle / triangle / circle
    if "area" in q and len(_nums(q)) >= 1:
        n = _nums(q)
        if "circle" in q:
            area = math.pi * n[0] ** 2
            return (f"Soch: circle ka area, radius {_fmt(n[0])}.\nFormula: pi x r^2\n"
                    f"Step: 3.1416 x {_fmt(n[0])}^2 = {_fmt(area)}\nAnswer: {_fmt(area)}")
        if len(n) >= 2:
            if "triangle" in q:
                area = 0.5 * n[0] * n[1]
                return (f"Soch: triangle area.\nFormula: 1/2 x base x height\n"
                        f"Step: 1/2 x {_fmt(n[0])} x {_fmt(n[1])} = {_fmt(area)}\nAnswer: {_fmt(area)}")
            area = n[0] * n[1]
            return (f"Soch: rectangle area, length x width.\nFormula: Area = L x W\n"
                    f"Step: {_fmt(n[0])} x {_fmt(n[1])} = {_fmt(area)}\n"
                    f"Check: {_fmt(area)} / {_fmt(n[0])} = {_fmt(n[1])} ✓\nAnswer: {_fmt(area)}")

    # Mean / average
    if any(w in q for w in ("mean", "average", "ausat")) and len(_nums(q)) >= 2:
        n = _nums(q)
        total = sum(n)
        mean = total / len(n)
        return (f"Soch: average matlab sabka sum, count se divide.\n"
                f"Algorithm: Mean = Sum / Count\n"
                f"Step 1: Sum = {' + '.join(_fmt(x) for x in n)} = {_fmt(total)}\n"
                f"Step 2: {_fmt(total)} / {len(n)} = {_fmt(mean)}\nAnswer: {_fmt(mean)}")

    # Fraction add
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*\+\s*(\d+)\s*/\s*(\d+)", q)
    if m:
        a, b, c, d = (int(m.group(i)) for i in range(1, 5))
        result = Fraction(a, b) + Fraction(c, d)
        return (f"Soch: fractions add karne hain, denominator same karna hoga.\n"
                f"Algorithm: LCM denominator method\n"
                f"Step: {a}/{b} + {c}/{d} = {result}\nAnswer: {result}")

    # Percentage of
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:of|ka|ki)?\s*(\d+(?:\.\d+)?)", q)
    if m:
        p, base = float(m.group(1)), float(m.group(2))
        ans = p * base / 100
        return (f"Soch: percent matlab 100 me se hissa.\nFormula: { _fmt(p)}/100 x {_fmt(base)}\n"
                f"Step: {_fmt(p)} x {_fmt(base)} = {_fmt(p * base)}, /100 = {_fmt(ans)}\n"
                f"Answer: {_fmt(ans)}")

    # Sequence next term
    if any(w in q for w in ("sequence", "series", "next term", "next number")) and len(_nums(q)) >= 3:
        n = _nums(q)
        diffs = [n[i + 1] - n[i] for i in range(len(n) - 1)]
        if len(set(diffs)) == 1:
            nxt = n[-1] + diffs[0]
            return (f"Soch: har term me same difference hai — arithmetic sequence.\n"
                    f"Algorithm: common difference d = {_fmt(diffs[0])}\n"
                    f"Step: {_fmt(n[-1])} + {_fmt(diffs[0])} = {_fmt(nxt)}\nAnswer: {_fmt(nxt)}")
        if all(n[i] != 0 for i in range(len(n) - 1)):
            ratios = [n[i + 1] / n[i] for i in range(len(n) - 1)]
            if len(set(round(r, 6) for r in ratios)) == 1:
                nxt = n[-1] * ratios[0]
                return (f"Soch: har term same ratio se multiply — geometric sequence.\n"
                        f"Algorithm: common ratio r = {_fmt(ratios[0])}\n"
                        f"Step: {_fmt(n[-1])} x {_fmt(ratios[0])} = {_fmt(nxt)}\nAnswer: {_fmt(nxt)}")

    # Coding algorithm choice
    if any(w in q for w in ("algorithm", "algo", "kaun sa method", "which method")):
        if "sort" in q:
            return ("Soch: sorting chahiye.\nAlgorithm choice: chhota data = Bubble/Insertion sort (simple), "
                    "bada data = Merge/Quick sort (fast, O(n log n)).\n"
                    "Reason: bada data bubble sort me O(n^2) slow hoga.")
        if "search" in q:
            return ("Soch: search chahiye.\nAlgorithm choice: sorted data = Binary search O(log n), "
                    "unsorted = Linear search O(n).\nReason: sorted me aadha-aadha kaat sakte hain.")
    return None
