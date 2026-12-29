"""Scam-Shield: paste any message, get risk score + reasons in Hinglish.

Unique user problem GPT/Claude don't specialize in: Indian students/families
face OTP, QR, fake job, deepfake and phishing scams daily. Kai Model flags
patterns offline, private, free. Rule+pattern scoring, honest limits.
"""
from __future__ import annotations

import re

SIGNALS = [
    (r"\botp\b|one time password", 30, "OTP manga gaya hai — bank/company kabhi OTP nahi mangti"),
    (r"share.*(password|pin|cvv)|password.*share", 30, "Password/PIN share karne ko bola gaya"),
    (r"urgent|turant|immediately|account.*(block|band|suspend)", 15, "Urgency pressure — scam ki pehchan"),
    (r"click.*(link|here)|bit\.ly|tinyurl", 15, "Suspicious link click karne ko bola gaya"),
    (r"lottery|prize|jeeta|won.*(rupees|rs|₹)|free.*money", 20, "Free paisa/lottery ka lalach"),
    (r"qr.*scan|scan.*qr|payment.*receive", 20, "QR scan karke paisa milne ka jhooth — QR se paisa jata hai, aata nahi"),
    (r"job|internship.*(fee|deposit|pay)|registration fee", 35, "Job ke naam par fee/deposit manga gaya"),
    (r"kyc.*(update|expire)|verify.*account.*link", 15, "Fake KYC update pressure"),
    (r"video call.*(paisa|money|urgent)|voice.*clone|deepfake", 15, "Deepfake/voice clone risk — family code word se verify karo"),
    (r"gift card|itunes|google play.*code", 20, "Gift card payment — classic scam"),
]


def check_scam(message: str) -> dict:
    text = message.lower()
    score, reasons = 0, []
    for pattern, points, reason in SIGNALS:
        if re.search(pattern, text):
            score += points
            reasons.append(reason)
    score = min(score, 100)
    if score >= 50:
        verdict = "HIGH RISK — ye scam lag raha hai. Reply mat karo, paisa/OTP mat do."
    elif score >= 25:
        verdict = "MEDIUM RISK — dhyaan do, official number par khud call karke verify karo."
    elif score > 0:
        verdict = "LOW RISK — kuch signals hain, verify karke aage badho."
    else:
        verdict = "No scam signal mila. Phir bhi OTP/password kabhi share mat karo."
    return {"score": score, "verdict": verdict, "reasons": reasons,
            "help": "Fraud ho gaya ho to 1930 call karo ya cybercrime.gov.in par report karo."}
