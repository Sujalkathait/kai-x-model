"""Hinglish training data (Issue 10): hand-written concepts + computed rows.

``build_hinglish_rows()`` is fully deterministic (fixed ranges, no RNG,
no clock): the same code always produces the same rows in the same
order, so ``data/hinglish.json`` can be regenerated and diffed.

Two kinds of rows, both short Hinglish Q&A in ``{question, answer,
category}`` shape (the shape ``dataset.qa_rows_to_text`` reads):

1. Hand-written core concepts (~110) across DSA/DBMS/CN/OS/SQL/Python/
   AI/cyber/scam/study/career -- written by hand, answers checked by eye.
2. Code-computed variants (maths, verbal, Python output, scam safety,
   study planning) -- every numeric/string answer is computed by the
   generator itself, never typed by hand, so it cannot drift wrong.

Rows are deduplicated by normalized question (lowercase, collapsed
whitespace, trailing punctuation stripped).  No empty question/answer.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

# ---------------------------------------------------------------- core ---
# (category, question, answer) -- hand-written, short Hinglish.
CORE: list[tuple[str, str, str]] = [
    # DSA
    ("hinglish-dsa", "Array kya hota hai?",
     "Array ek hi type ke elements ki line hoti hai jo continuous memory me rehte hain. Index se kisi bhi element ko O(1) me access kar sakte ho."),
    ("hinglish-dsa", "Linked list aur array me kya farak hai?",
     "Array ka size fixed hota hai aur index access fast hai. Linked list me har node next node ka address rakhta hai, size badh sakta hai par access ke liye shuru se chalna padta hai."),
    ("hinglish-dsa", "Stack kya hota hai, example do?",
     "Stack LIFO hota hai: jo last me gaya, wahi pehle bahar aata hai. Jaise plates ka dhair. Push matlab upar rakho, pop matlab upar se uthao."),
    ("hinglish-dsa", "Queue kya hoti hai?",
     "Queue FIFO hoti hai: jo pehle aaya, wahi pehle bahar. Jaise ticket ki line. Enqueue matlab peeche judna, dequeue matlab aage se nikalna."),
    ("hinglish-dsa", "Binary search kab use karte hain?",
     "Jab data sorted ho. Beech wala element dekho, chhota hai to right half, bada hai to left half. Har step me aadha data kat jata hai, isliye O(log n) time lagta hai."),
    ("hinglish-dsa", "Hash map kaise kaam karta hai?",
     "Hash map key ko hash function se ek index me badalta hai aur value wahan rakhta hai. Isliye average case me search, insert, delete teeno O(1) hote hain."),
    ("hinglish-dsa", "Recursion kya hota hai?",
     "Jab function khud ko hi chhoti problem ke liye call kare, use recursion kehte hain. Base case zaroor hona chahiye, warna function rukega hi nahi."),
    ("hinglish-dsa", "BFS aur DFS me kya farak hai?",
     "BFS level by level chalta hai aur queue use karta hai. DFS ek raaste me gehra jata hai aur stack ya recursion use karta hai."),
    ("hinglish-dsa", "Time complexity kya hoti hai?",
     "Time complexity batati hai ki input badhne par algorithm ka time kitni tezi se badhega. O(1) sabse fast, phir O(log n), O(n), O(n log n), O(n^2)."),
    ("hinglish-dsa", "Sorting me quicksort fast kyun mana jata hai?",
     "Quicksort ek pivot chun ke chhote elements left aur bade right kar deta hai, phir dono hisso ko alag sort karta hai. Average case O(n log n) hota hai."),
    # DBMS
    ("hinglish-dbms", "DBMS kya hota hai?",
     "DBMS ek software hai jo data ko store, search, update aur secure karne me madad karta hai. MySQL aur PostgreSQL iske example hain."),
    ("hinglish-dbms", "Primary key kya hoti hai?",
     "Primary key har row ko uniquely pehchanti hai. Ye duplicate nahi ho sakti aur NULL bhi nahi ho sakti."),
    ("hinglish-dbms", "Foreign key kya hoti hai?",
     "Foreign key ek table ke column ko dusri table ki primary key se jodti hai. Isse dono tables ke beech relation banta hai aur galat data nahi ghusta."),
    ("hinglish-dbms", "Normalization kya hota hai?",
     "Normalization me badi table ko chhoti tables me todte hain taaki duplicate data kam ho. 1NF, 2NF, 3NF iske steps hain."),
    ("hinglish-dbms", "ACID properties kya hain?",
     "ACID matlab Atomicity, Consistency, Isolation, Durability. Ye guarantee karte hain ki transaction ya to pura hoga ya bilkul nahi, aur data hamesha sahi rahega."),
    ("hinglish-dbms", "Index database me kyun banate hain?",
     "Index book ke peeche wale index jaisa hai: bina puri table padhe row jaldi mil jati hai. Search fast hota hai, par insert thoda slow ho jata hai."),
    ("hinglish-dbms", "SQL aur NoSQL me kya farak hai?",
     "SQL database table aur fixed schema use karta hai, jaise MySQL. NoSQL flexible hota hai, document ya key-value form me data rakhta hai, jaise MongoDB."),
    ("hinglish-dbms", "Transaction kya hota hai?",
     "Transaction database ke kaamo ka ek group hai jo ek unit ki tarah chalta hai. Beech me fail ho jaye to sab kuch rollback ho jata hai."),
    ("hinglish-dbms", "JOIN kya karta hai?",
     "JOIN do ya zyada tables ko common column ke basis par jod kar ek result deta hai. INNER JOIN sirf matching rows deta hai."),
    ("hinglish-dbms", "Deadlock database me kab hota hai?",
     "Jab do transaction ek dusre ke lock ka wait karte rahein aur koi aage na badhe, use deadlock kehte hain. DBMS ek ko rollback karke rasta kholta hai."),
    # Computer Networks
    ("hinglish-cn", "IP address kya hota hai?",
     "IP address network par har device ka unique number wala address hai, jaise ghar ka pata. Isi se data sahi device tak pahunchta hai."),
    ("hinglish-cn", "TCP aur UDP me kya farak hai?",
     "TCP reliable hai: data pahuncha ya nahi, confirm karta hai, isliye thoda slow hai. UDP fast hai par guarantee nahi deta, isliye video call aur gaming me use hota hai."),
    ("hinglish-cn", "DNS kya karta hai?",
     "DNS website ke naam ko IP address me badalta hai. Tum google.com likhte ho, DNS batata hai ki uska server kis IP par hai."),
    ("hinglish-cn", "HTTP aur HTTPS me kya farak hai?",
     "HTTPS me data encrypt hokar jata hai, HTTP me plain jata hai. Isliye password ya payment wali site par hamesha HTTPS hona chahiye."),
    ("hinglish-cn", "Router aur switch me kya farak hai?",
     "Switch ek hi network ke devices ko jodta hai. Router alag-alag networks ko jodta hai, jaise tumhare ghar ko internet se."),
    ("hinglish-cn", "OSI model ki layers kitni hain?",
     "OSI model me 7 layers hain: Physical, Data Link, Network, Transport, Session, Presentation, Application. Neeche se upar data har layer se guzarta hai."),
    ("hinglish-cn", "MAC address kya hota hai?",
     "MAC address network card ka permanent hardware address hai. IP badal sakta hai, MAC factory se fixed aata hai."),
    ("hinglish-cn", "Bandwidth kya hoti hai?",
     "Bandwidth batati hai ki ek second me kitna data ja sakta hai. Zyada bandwidth matlab ek saath zyada data, jaise chaudi sadak par zyada gaadiyan."),
    ("hinglish-cn", "Firewall kya karta hai?",
     "Firewall network ke darwaze par guard jaisa hai. Rules ke hisaab se decide karta hai ki kaunsa traffic andar aayega aur kaunsa block hoga."),
    ("hinglish-cn", "VPN kya hota hai?",
     "VPN tumhare internet traffic ko encrypt karke ek secure tunnel se bhejta hai. Isse public Wi-Fi par bhi data private rehta hai."),
    # Operating System
    ("hinglish-os", "Operating system kya karta hai?",
     "OS hardware aur user ke beech ka manager hai. Ye CPU, memory, files aur devices ko sambhalta hai taaki apps aaram se chal sakein."),
    ("hinglish-os", "Process aur thread me kya farak hai?",
     "Process ek chal raha program hai jiki apni memory hoti hai. Thread process ke andar ka chhota kaam hai, threads memory share karte hain isliye halke hote hain."),
    ("hinglish-os", "RAM aur ROM me kya farak hai?",
     "RAM temporary memory hai, power band to data gaya. ROM permanent hai, usme boot jaise zaroori instructions rehte hain."),
    ("hinglish-os", "Deadlock OS me kab hota hai?",
     "Jab processes ek dusre ke resource ka wait karein aur koi aage na badhe. Char conditions ek saath hon tabhi deadlock banta hai."),
    ("hinglish-os", "Virtual memory kya hoti hai?",
     "Virtual memory disk ke hisse ko RAM jaisa use karti hai. Isse bade program bhi chhoti RAM me chal jate hain, bas thode slow."),
    ("hinglish-os", "CPU scheduling kyun karte hain?",
     "Ek CPU par kai process hote hain. Scheduling decide karti hai ki pehle kisko CPU milega, taaki koi process zyada wait na kare."),
    ("hinglish-os", "Kernel kya hota hai?",
     "Kernel OS ka dil hai. Ye seedha hardware se baat karta hai aur memory, process, device sab control karta hai."),
    ("hinglish-os", "Paging kya hoti hai?",
     "Paging me memory ko barabar size ke pages me baant dete hain. Isse program ko continuous memory ki zaroorat nahi padti."),
    ("hinglish-os", "Multitasking kya hai?",
     "Multitasking matlab ek saath kai kaam chalana. CPU tezi se switch karta hai isliye lagta hai sab ek saath chal raha hai."),
    ("hinglish-os", "File system kya hota hai?",
     "File system disk par files ko rakhne aur dhundhne ka tareeka hai. NTFS, ext4 iske example hain."),
    # SQL
    ("hinglish-sql", "SELECT query kya karti hai?",
     "SELECT table se data nikalti hai. SELECT name FROM students likhne se students table ke saare naam mil jayenge."),
    ("hinglish-sql", "WHERE clause kyun use karte hain?",
     "WHERE condition laga kar sirf wahi rows milti hain jo chahiye. Bina WHERE ke puri table aa jayegi."),
    ("hinglish-sql", "GROUP BY kya karta hai?",
     "GROUP BY same value wali rows ko ek group bana deta hai. Phir COUNT, SUM, AVG jaise function har group par lagte hain."),
    ("hinglish-sql", "DELETE aur TRUNCATE me kya farak hai?",
     "DELETE condition se kuch rows hatati hai aur rollback ho sakti hai. TRUNCATE puri table khali kar deti hai aur tez hoti hai."),
    ("hinglish-sql", "DISTINCT kya karta hai?",
     "DISTINCT duplicate values hata kar sirf unique values deta hai. Jaise shehron ki list me har sheher ek hi baar."),
    ("hinglish-sql", "ORDER BY kya karta hai?",
     "ORDER BY result ko sort karta hai. ASC matlab chhote se bada, DESC matlab bade se chhota."),
    ("hinglish-sql", "COUNT aur SUM me kya farak hai?",
     "COUNT rows ginata hai, SUM numbers ko jodta hai. COUNT(*) saari rows, SUM(salary) kul salary dega."),
    ("hinglish-sql", "NULL ka matlab SQL me kya hai?",
     "NULL matlab value hai hi nahi, zero ya khali string nahi. NULL check karne ke liye IS NULL likhte hain, = NULL nahi."),
    ("hinglish-sql", "Subquery kya hoti hai?",
     "Subquery ek query ke andar dusri query hai. Andar wali pehle chalti hai aur uska result bahar wali use karti hai."),
    ("hinglish-sql", "Index SQL me kab banana chahiye?",
     "Jis column par baar-baar search ya JOIN ho, uspar index banao. Par har column par index mat banao, insert slow ho jayega."),
    # Python
    ("hinglish-python", "Python list aur tuple me kya farak hai?",
     "List badli ja sakti hai, tuple nahi badalta. List ke liye [] aur tuple ke liye () use hota hai."),
    ("hinglish-python", "Python me function kaise banate hain?",
     "def keyword se. Jaise def add(a, b): ke neeche return a + b likho. Phir add(2, 3) call karne par 5 milega."),
    ("hinglish-python", "Python me dictionary kya hoti hai?",
     "Dictionary key-value jodi rakhti hai, jaise {'name': 'Sujal', 'age': 20}. Key dekar value turant mil jati hai."),
    ("hinglish-python", "for loop Python me kaise chalta hai?",
     "for loop har item ko ek-ek karke leta hai. for i in range(5): likhne se i ki value 0, 1, 2, 3, 4 hogi."),
    ("hinglish-python", "Python me indentation kyun zaroori hai?",
     "Python me {} nahi hote, indentation hi batata hai ki kaunsi line kis block ke andar hai. Galat indentation par IndentationError aata hai."),
    ("hinglish-python", "append aur extend me kya farak hai?",
     "append ek item list ke end me jodta hai. extend dusri list ke saare items ek-ek karke jodta hai."),
    ("hinglish-python", "Python me string kaise reverse karein?",
     "Slicing se: s[::-1] likhne se string ulti ho jati hai. Jaise 'kai'[::-1] se 'iak' milega."),
    ("hinglish-python", "try-except kyun use karte hain?",
     "Error aane par program crash na ho, isliye risky code try me aur error handling except me likhte hain."),
    ("hinglish-python", "Python me class kya hoti hai?",
     "Class ek blueprint hai jisse objects bante hain. Jaise Student class se kai student objects ban sakte hain."),
    ("hinglish-python", "pip kya karta hai?",
     "pip Python ke packages install karta hai. pip install requests likhne se requests library aa jati hai."),
    # AI / ML
    ("hinglish-ai", "AI aur ML me kya farak hai?",
     "AI badi field hai jisme machine samajhdari wala kaam karti hai. ML uska hissa hai jisme machine data se pattern seekhti hai."),
    ("hinglish-ai", "Neural network kya hota hai?",
     "Neural network layers me jude chhote units ka jaal hai. Har unit input ko weight se guna karke aage bhejta hai, aur training me weights sudharte hain."),
    ("hinglish-ai", "Transformer model kaise kaam karta hai?",
     "Transformer attention use karta hai: har word dusre words ko dekh kar samajhta hai ki kaunsa word kitna important hai. GPT jaise model isi par bane hain."),
    ("hinglish-ai", "Token kya hota hai AI me?",
     "Token text ka chhota tukda hai, pura word ya word ka hissa. Model text ko pehle tokens me todta hai, phir unpar kaam karta hai."),
    ("hinglish-ai", "Training aur inference me kya farak hai?",
     "Training me model data se seekhta hai aur weights badalte hain. Inference me seekha hua model naye sawal ka jawab deta hai, weights nahi badalte."),
    ("hinglish-ai", "Overfitting kya hota hai?",
     "Jab model training data ko rat leta hai aur naye data par fail hota hai, use overfitting kehte hain. Zyada data aur regularization se bachta hai."),
    ("hinglish-ai", "Dataset kya hota hai?",
     "Dataset training ke liye rakha gaya data ka collection hai. Achha aur saaf data hi achha model banata hai."),
    ("hinglish-ai", "Prompt kya hota hai?",
     "Prompt wo instruction hai jo tum AI ko dete ho. Prompt jitna saaf hoga, jawab utna hi sahi milega."),
    ("hinglish-ai", "Embedding kya hoti hai?",
     "Embedding word ya sentence ko numbers ki list me badal deti hai. Milte-julte matlab wale words ke numbers bhi paas-paas hote hain."),
    ("hinglish-ai", "GPU training me kyun use hota hai?",
     "GPU ek saath hazaaro chhoti calculations kar sakta hai. Neural network ki maths bhi aisi hi hoti hai, isliye training CPU se bahut tez hoti hai."),
    # Cyber security
    ("hinglish-cyber", "Phishing kya hota hai?",
     "Phishing me attacker nakli message ya website se tumse password ya paisa nikalwata hai. Link par click karne se pehle hamesha check karo."),
    ("hinglish-cyber", "Strong password kaisa hona chahiye?",
     "Kam se kam 12 characters, bade-chhote akshar, number aur symbol mila kar. Har site ke liye alag password rakho."),
    ("hinglish-cyber", "Two factor authentication kya hai?",
     "2FA me password ke baad ek aur proof lagta hai, jaise phone par aaya code. Password chori ho jaye tab bhi account bacha rehta hai."),
    ("hinglish-cyber", "Malware kya hota hai?",
     "Malware nuksan pahunchane wala software hai, jaise virus, trojan, ransomware. Ye data chura sakta hai ya device band kar sakta hai."),
    ("hinglish-cyber", "Ransomware kya karta hai?",
     "Ransomware tumhari files ko lock (encrypt) kar deta hai aur kholne ke badle paisa mangta hai. Backup rakhna isse bachne ka best tareeka hai."),
    ("hinglish-cyber", "Encryption kya hoti hai?",
     "Encryption data ko aise code me badal deti hai jo bina key ke padha nahi ja sakta. Sahi key wala hi use wapas padh sakta hai."),
    ("hinglish-cyber", "Public Wi-Fi par kya dhyan rakhein?",
     "Public Wi-Fi par banking ya payment mat karo. Zaroor ho to VPN use karo aur kaam ke baad logout kar do."),
    ("hinglish-cyber", "SQL injection kya hota hai?",
     "SQL injection me attacker input box me SQL code ghusa kar database se data nikal leta hai. Bachav ke liye parameterized query use karo."),
    ("hinglish-cyber", "XSS attack kya hota hai?",
     "XSS me attacker website me apna JavaScript ghusa deta hai jo dusre user ke browser me chalta hai. Input ko escape karna iska bachav hai."),
    ("hinglish-cyber", "Ethical hacking kya hoti hai?",
     "Ethical hacking me permission lekar system ki kamzori dhundhte hain taaki use theek kiya ja sake. Bina permission hacking galat aur illegal hai."),
    # Scam safety
    ("hinglish-scam", "OTP kisi ko kyun nahi dena chahiye?",
     "OTP tumhare account ki chabi hai. Bank ya koi company kabhi OTP nahi mangti. Jo OTP mange, wo pakka scam hai."),
    ("hinglish-scam", "Koi bole account band ho jayega, link par click karo, to kya karein?",
     "Ghabrao mat, link par click mat karo. Khud bank ki official app ya number par check karo. Jaldbazi karwana scam ki pehchan hai."),
    ("hinglish-scam", "Online fraud ho jaye to sabse pehle kya karein?",
     "Turant 1930 par call karo aur cybercrime.gov.in par complaint karo. Jitni jaldi report, paisa wapas milne ka chance utna zyada."),
    ("hinglish-scam", "QR code scan karne se paisa aata hai ya jata hai?",
     "QR scan karke PIN dalne se paisa jata hai, aata nahi. Paisa lene ke liye kabhi PIN nahi dalna padta."),
    ("hinglish-scam", "Koi screen share karne ko bole to kya karein?",
     "Kabhi screen share mat karo. Screen share se samne wala tumhara OTP aur password dekh sakta hai. Call kaat do."),
    ("hinglish-scam", "Nakli customer care number kaise pehchanein?",
     "Google par mile random number par bharosa mat karo. Hamesha company ki official website ya app se number lo."),
    ("hinglish-scam", "Job ke liye pehle paisa mange to kya samjhein?",
     "Asli company job dene ke paise nahi mangti. Registration fee ya security deposit mangna scam ki nishani hai."),
    ("hinglish-scam", "Lottery jeetne ka message aaye to kya karein?",
     "Bina ticket kharide lottery nahi jeeti jaati. Aisa message scam hai, delete kar do aur koi detail mat do."),
    ("hinglish-scam", "APK file WhatsApp par aaye to install karein?",
     "Bilkul nahi. WhatsApp par aayi APK me malware ho sakta hai jo bank details chura le. App hamesha Play Store se lo."),
    ("hinglish-scam", "UPI PIN kab dalna chahiye?",
     "UPI PIN sirf paisa bhejne par dalta hai. Paisa lene ke liye PIN mange to samajh jao scam hai."),
    # Study
    ("hinglish-study", "Exam ke liye revision kaise karein?",
     "Pehle syllabus ko chhote hisso me baanto, har din ek hissa padho aur agle din purana dohrao. Last din sirf notes aur formula dekho."),
    ("hinglish-study", "Padhai me focus kaise badhayein?",
     "Phone dusre kamre me rakho, 25 minute padho phir 5 minute break lo. Ek time par ek hi topic rakho."),
    ("hinglish-study", "Notes kaise banayein jo exam me kaam aayein?",
     "Apne shabdon me chhote points likho, diagram banao aur formula alag se likho. Ratta nahi, samajh kar likha note yaad rehta hai."),
    ("hinglish-study", "Back paper ki taiyari kaise karein?",
     "Pichhle saal ke paper dekho, jo topic baar-baar aaye pehle wahi karo. Roz thoda-thoda padho, last week par mat chhodo."),
    ("hinglish-study", "Formula yaad kaise rakhein?",
     "Formula ko likh-likh kar practice karo aur har formula ke 2-3 sawal khud solve karo. Sirf padhne se formula yaad nahi hota."),
    ("hinglish-study", "Coding practice roz kitni karni chahiye?",
     "Roz 1-2 sawal khud solve karo, copy mat karo. Atko to pehle khud socho, phir hint dekho. Consistency speed se zyada important hai."),
    ("hinglish-study", "Semester me CGPA kaise sudharein?",
     "Har subject ke internal marks pakke karo, assignment time par do aur exam se pehle previous paper solve karo. Chhote marks hi CGPA uthate hain."),
    ("hinglish-study", "Lambi theory kaise yaad karein?",
     "Theory ko points me todo, har point ko ek example se jodo. Phir bina dekhe bol-bol kar dohrao, aise yaad pakka hota hai."),
    ("hinglish-study", "Padhai ka timetable kaise banayein?",
     "Pehle mushkil subject ko subah rakho jab dimaag fresh ho. Har subject ko chhota time do aur beech me break rakho, warna timetable chalega nahi."),
    ("hinglish-study", "Exam hall me time kaise manage karein?",
     "Pehle pura paper padho, aasan sawal pehle karo. Ek sawal par atke raho to use chhod kar aage badho, baad me wapas aao."),
    # Career
    ("hinglish-career", "GitHub par profile kaise achhi banayein?",
     "Apne projects ke saaf README likho, roz thoda code push karo aur dusro ke project me chhota contribution karo. Profile tumhara kaam dikhati hai."),
    ("hinglish-career", "Resume me kya likhna chahiye?",
     "Skills, projects aur jo sach me aata hai wahi likho. Project me kya banaya aur kaunsi technology use ki, ye saaf likho."),
    ("hinglish-career", "Internship kaise dhundhein?",
     "LinkedIn aur company ki website par apply karo, saath me apna project dikhao. Chhoti company se shuru karna bhi sahi hai, experience milta hai."),
    ("hinglish-career", "Interview me DSA kyun puchte hain?",
     "DSA se pata chalta hai ki tum problem ko soch kar solve kar sakte ho ya nahi. Company ko yahi skill sabse zyada chahiye."),
    ("hinglish-career", "Open source contribution kaise shuru karein?",
     "Kisi project ke good first issue se shuru karo. Pehle CONTRIBUTING file padho, chhota fix karo aur saaf PR bhejo."),
    ("hinglish-career", "Portfolio website me kya rakhein?",
     "Apne best 3-4 project, skills aur contact rakho. Har project ka live link aur GitHub link do."),
    ("hinglish-career", "English interview ke liye kaise sudharein?",
     "Roz 10 minute zor se bolo, apne project ko English me samjhane ki practice karo. Galti se daro mat, bolne se hi sudhregi."),
    ("hinglish-career", "Hackathon me hissa kyun lein?",
     "Hackathon me kam time me project banana seekhte ho aur team work bhi aata hai. Resume me bhi achha lagta hai."),
    ("hinglish-career", "Freelancing kaise shuru karein?",
     "Pehle ek skill pakki karo, chhote kaam se shuru karo aur kaam time par do. Pehle client ka achha review hi agla kaam dilata hai."),
    ("hinglish-career", "LinkedIn profile kaise banayein?",
     "Saaf photo, apni skill wali headline aur projects likho. Jo seekho wo post karo, logon ko pata chalta hai tum kya kar rahe ho."),
]


# ------------------------------------------------------------- computed ---
def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def _maths_rows(add) -> None:
    cat = "hinglish-maths"
    # arithmetic: add / subtract / multiply / exact division
    for i in range(30):
        a, b = 37 + 29 * i, 18 + 13 * i
        add(f"{a} aur {b} ko jodne par kya milega?",
            f"Dono ko jodo: {a} + {b} = {a + b}. Answer: {a + b}", cat)
        add(f"{a + b} me se {b} ghatao to kitna bacha?",
            f"Ghatana hai: {a + b} - {b} = {a}. Answer: {a}", cat)
        x, y = 6 + i, 4 + (i % 9)
        add(f"{x} ko {y} se guna karne par kya aayega?",
            f"Guna karo: {x} x {y} = {x * y}. Answer: {x * y}", cat)
        add(f"{x * y} ko {y} se bhaag do to kitna milega?",
            f"Bhaag do: {x * y} / {y} = {x}. Answer: {x}", cat)
    # percentage of a number + percentage increase/decrease
    for i, p in enumerate([5, 10, 12, 15, 20, 25, 30, 35, 40, 45,
                           50, 55, 60, 65, 70, 75, 80, 85, 90, 95]):
        n = [200, 400, 500, 800, 1000][i % 5]
        add(f"{n} ka {p}% kitna hoga?",
            f"Formula: {p}/100 x {n} = {_fmt(p * n / 100)}. Answer: {_fmt(p * n / 100)}", cat)
        price = 400 + 100 * i
        add(f"Ek cheez {price} rupaye ki hai, {p}% discount ke baad kitne ki milegi?",
            f"Discount = {_fmt(p * price / 100)} rupaye. {price} - {_fmt(p * price / 100)} = "
            f"{_fmt(price - p * price / 100)}. Answer: {_fmt(price - p * price / 100)} rupaye", cat)
    # simple interest
    for i in range(20):
        principal, rate, years = 2000 + 1500 * i, 4 + (i % 8), 1 + (i % 5)
        si = principal * rate * years / 100
        add(f"{principal} rupaye par {rate}% saalana byaj se {years} saal ka simple interest kitna hoga?",
            f"SI = P x R x T / 100 = {principal} x {rate} x {years} / 100 = {_fmt(si)}. "
            f"Answer: {_fmt(si)} rupaye", cat)
    # area / perimeter
    for i in range(15):
        length, width = 6 + 2 * i, 4 + i
        add(f"Ek rectangle ki lambai {length} cm aur chaudai {width} cm hai, area kitna hoga?",
            f"Area = lambai x chaudai = {length} x {width} = {length * width}. "
            f"Answer: {length * width} cm^2", cat)
        add(f"Usi rectangle (lambai {length} cm, chaudai {width} cm) ka perimeter kitna hoga?",
            f"Perimeter = 2 x (lambai + chaudai) = 2 x {length + width} = {2 * (length + width)}. "
            f"Answer: {2 * (length + width)} cm", cat)
        side = 5 + i
        add(f"Ek square ki side {side} cm hai, uska area kitna hoga?",
            f"Square ka area = side x side = {side} x {side} = {side * side}. "
            f"Answer: {side * side} cm^2", cat)
    # sequences: AP next term, GP next term
    for i in range(20):
        start, diff = 3 + 2 * i, 2 + (i % 7)
        seq = [start + diff * k for k in range(4)]
        add(f"Series {', '.join(map(str, seq))} ka agla number kya hoga?",
            f"Har baar {diff} badh raha hai. {seq[-1]} + {diff} = {seq[-1] + diff}. "
            f"Answer: {seq[-1] + diff}", cat)
        gstart, ratio = 2 + (i % 5), 2 + (i % 3)
        gseq = [gstart * ratio ** k for k in range(4)]
        add(f"Series {', '.join(map(str, gseq))} ka agla number kya hoga?",
            f"Har baar {ratio} se guna ho raha hai. {gseq[-1]} x {ratio} = {gseq[-1] * ratio}. "
            f"Answer: {gseq[-1] * ratio}", cat)
    # HCF / LCM
    for i in range(20):
        a, b = 12 + 6 * i, 18 + 9 * i
        hcf = math.gcd(a, b)
        add(f"{a} aur {b} ka HCF kitna hai?",
            f"Dono ko sabse bade common factor se dekho. HCF = {hcf}. Answer: {hcf}", cat)
        add(f"{a} aur {b} ka LCM kitna hai?",
            f"LCM = {a} x {b} / HCF = {a * b} / {hcf} = {a * b // hcf}. "
            f"Answer: {a * b // hcf}", cat)
    # average / ratio / speed / profit-loss
    for i in range(15):
        nums = [10 + 3 * i, 20 + 3 * i, 30 + 3 * i]
        avg = sum(nums) / 3
        add(f"{nums[0]}, {nums[1]} aur {nums[2]} ka average kitna hai?",
            f"Sum = {sum(nums)}, kul 3 number. {sum(nums)} / 3 = {_fmt(avg)}. "
            f"Answer: {_fmt(avg)}", cat)
        hours = 2 + (i % 4)
        dist = hours * (35 + 5 * i)  # divisible: exact speed
        add(f"Ek gaadi {dist} km ka safar {hours} ghante me karti hai, speed kitni hai?",
            f"Speed = doori / samay = {dist} / {hours} = {_fmt(dist / hours)}. "
            f"Answer: {_fmt(dist / hours)} km/h", cat)
        cost, gain = 500 + 100 * i, 50 + 25 * i
        add(f"Ek cheez {cost} rupaye me kharidi aur {cost + gain} me bechi, munafa kitna hua?",
            f"Munafa = bechne ki keemat - kharid ki keemat = {cost + gain} - {cost} = {gain}. "
            f"Answer: {gain} rupaye", cat)
        total, r1, r2 = 100 * (3 + i), 2 + (i % 3), 3 + (i % 4)
        part = total * r1 // (r1 + r2) if total % (r1 + r2) == 0 else None
        if part is not None:
            add(f"{total} rupaye ko {r1}:{r2} ke ratio me baanto, pehle hisse me kitne aayenge?",
                f"Kul hisse = {r1 + r2}. Pehla hissa = {total} x {r1}/{r1 + r2} = {part}. "
                f"Answer: {part} rupaye", cat)
    # squares / cubes / roots / factorial / prime check
    for i in range(15):
        n = 7 + i
        add(f"{n} ka square kitna hota hai?",
            f"{n} x {n} = {n * n}. Answer: {n * n}", cat)
        add(f"{n * n} ka square root kitna hai?",
            f"{n} x {n} = {n * n}, isliye sqrt({n * n}) = {n}. Answer: {n}", cat)
        m = 3 + (i % 8)
        add(f"{m} ka cube kitna hota hai?",
            f"{m} x {m} x {m} = {m ** 3}. Answer: {m ** 3}", cat)
        f = 3 + (i % 6)
        add(f"{f} factorial ({f}!) ki value kya hai?",
            f"{' x '.join(str(k) for k in range(f, 0, -1))} = {math.factorial(f)}. "
            f"Answer: {math.factorial(f)}", cat)
    for n in [11, 13, 17, 19, 23, 29, 31, 37, 41, 43]:
        add(f"Kya {n} ek prime number hai?",
            f"Haan, {n} sirf 1 aur {n} se kata hai, isliye prime hai. Answer: Haan, prime hai", cat)
    for n in [15, 21, 25, 27, 33, 35, 39, 45, 49, 51]:
        factor = next(k for k in range(2, n) if n % k == 0)
        add(f"Kya {n} ek prime number hai?",
            f"Nahi, {n} = {factor} x {n // factor} hota hai, isliye prime nahi hai. "
            f"Answer: Nahi, prime nahi hai", cat)
    # linear equation
    for i in range(20):
        coef, const, x = 2 + (i % 8), 3 + 2 * i, 2 + i
        add(f"Agar {coef}x + {const} = {coef * x + const} hai, to x ki value kya hai?",
            f"{coef}x = {coef * x + const} - {const} = {coef * x}, isliye x = {x}. Answer: x = {x}",
            cat)


_SYNONYMS = {
    "happy": "joyful", "big": "large", "fast": "quick", "smart": "clever",
    "brave": "bold", "calm": "peaceful", "strong": "powerful", "rich": "wealthy",
    "begin": "start", "end": "finish", "help": "assist", "ask": "inquire",
    "buy": "purchase", "build": "construct", "choose": "select", "show": "display",
    "easy": "simple", "hard": "difficult", "bright": "shining", "dark": "dim",
    "angry": "furious", "tired": "exhausted", "happy2": None, "quick": "rapid",
    "small": "tiny", "beautiful": "pretty", "important": "significant",
    "different": "distinct", "correct": "accurate", "wrong": "incorrect",
    "near": "close", "far": "distant", "new": "fresh", "old": "ancient",
    "good": "excellent", "bad": "terrible",
}
_ANTONYMS = {
    "happy": "sad", "big": "small", "fast": "slow", "hot": "cold",
    "day": "night", "up": "down", "open": "closed", "rich": "poor",
    "strong": "weak", "brave": "cowardly", "easy": "difficult", "early": "late",
    "near": "far", "new": "old", "good": "bad", "right": "wrong",
    "high": "low", "long": "short", "full": "empty", "hard": "soft",
    "bright": "dark", "clean": "dirty", "safe": "dangerous", "win": "lose",
    "start": "finish", "give": "take", "love": "hate", "laugh": "cry",
    "first": "last", "always": "never", "more": "less", "buy": "sell",
    "push": "pull", "sit": "stand", "inside": "outside", "above": "below",
}
_ODD_SETS = [
    (["apple", "banana", "mango", "car"], "car", "baaki sab phal hain"),
    (["dog", "cat", "cow", "table"], "table", "baaki sab janwar hain"),
    (["red", "blue", "green", "chair"], "chair", "baaki sab rang hain"),
    (["pen", "pencil", "eraser", "bus"], "bus", "baaki sab likhne ki cheezein hain"),
    (["cricket", "football", "hockey", "banana"], "banana", "baaki sab khel hain"),
    (["Monday", "Tuesday", "Friday", "January"], "January", "baaki sab din hain, January mahina hai"),
    (["rose", "lotus", "sunflower", "mango"], "mango", "baaki sab phool hain"),
    (["car", "bus", "train", "apple"], "apple", "baaki sab sawari hain"),
    (["eye", "ear", "nose", "shoe"], "shoe", "baaki sab shareer ke hisse hain"),
    (["Python", "Java", "C++", "cricket"], "cricket", "baaki sab programming language hain"),
    (["circle", "square", "triangle", "red"], "red", "baaki sab aakritiyan hain"),
    (["milk", "water", "juice", "bread"], "bread", "baaki sab peene ki cheezein hain"),
    (["doctor", "teacher", "engineer", "hospital"], "hospital", "baaki sab peshe hain"),
    (["gold", "silver", "copper", "wood"], "wood", "baaki sab dhaatu hain"),
    (["winter", "summer", "monsoon", "Monday"], "Monday", "baaki sab mausam hain"),
    (["book", "notebook", "magazine", "television"], "television", "baaki sab padhne ki cheezein hain"),
    (["sparrow", "pigeon", "parrot", "dog"], "dog", "baaki sab pakshi hain"),
    (["shirt", "pant", "jacket", "spoon"], "spoon", "baaki sab kapde hain"),
    (["table", "chair", "bed", "car"], "car", "baaki sab furniture hain"),
    (["guitar", "piano", "flute", "cricket"], "cricket", "baaki sab baaje hain"),
]
_VOWEL_WORDS = ["education", "computer", "python", "database", "network",
                "algorithm", "keyboard", "internet", "security", "password",
                "function", "variable", "compiler", "software", "hardware",
                "student", "college", "science", "machine", "learning",
                "beautiful", "important", "question", "answer", "language"]


def _verbal_rows(add) -> None:
    cat = "hinglish-verbal"
    for word, syn in _SYNONYMS.items():
        if syn is None:
            continue
        add(f"'{word}' ka synonym (same matlab wala shabd) kya hai?",
            f"'{word}' ka synonym '{syn}' hai. Answer: {syn}", cat)
    for word, ant in _ANTONYMS.items():
        add(f"'{word}' ka antonym (ulta matlab wala shabd) kya hai?",
            f"'{word}' ka ulta '{ant}' hota hai. Answer: {ant}", cat)
    for i, (words, odd, why) in enumerate(_ODD_SETS):
        rotated = words[i % 4:] + words[:i % 4]
        add(f"Odd one out batao: {', '.join(rotated)}",
            f"'{odd}' alag hai kyunki {why}. Answer: {odd}", cat)
    for word in _VOWEL_WORDS:
        vowels = [c for c in word if c in "aeiou"]
        add(f"'{word}' shabd me kitne vowels hain?",
            f"Vowels hain: {', '.join(vowels) if vowels else 'koi nahi'}. "
            f"Kul {len(vowels)} vowels hain. Answer: {len(vowels)}", cat)
        add(f"'{word}' shabd me kul kitne akshar (letters) hain?",
            f"'{word}' ko gino to {len(word)} letters hain. Answer: {len(word)}", cat)


def _coding_rows(add) -> None:
    cat = "hinglish-coding"
    for i in range(15):
        a, b, c = 2 + i, 3 + (i % 6), 4 + (i % 5)
        add(f"Python me print({a} + {b} * {c}) ka output kya hoga?",
            f"Pehle guna hota hai: {b} * {c} = {b * c}, phir {a} + {b * c} = {a + b * c}. "
            f"Answer: {a + b * c}", cat)
        add(f"Python me print(({a} + {b}) * {c}) ka output kya hoga?",
            f"Pehle bracket: {a} + {b} = {a + b}, phir {a + b} * {c} = {(a + b) * c}. "
            f"Answer: {(a + b) * c}", cat)
        n = 5 + i
        add(f"Python me print({n} // 2) aur print({n} % 2) kya denge?",
            f"// bhaag ka pura hissa deta hai: {n // 2}. % bacha hua deta hai: {n % 2}. "
            f"Answer: {n // 2} aur {n % 2}", cat)
        add(f"Python me range({n}) se kul kitne number milenge?",
            f"range({n}) 0 se {n - 1} tak jata hai, kul {n} number. Answer: {n}", cat)
        total = sum(range(1, n + 1))
        add(f"1 se {n} tak ke numbers ka sum kitna hoga?",
            f"Formula n(n+1)/2 = {n} x {n + 1} / 2 = {total}. Answer: {total}", cat)
    words = ["python", "kai", "model", "hinglish", "database", "network",
             "security", "student", "college", "computer"]
    for word in words:
        add(f"Python me len('{word}') kya dega?",
            f"len() akshar ginata hai. '{word}' me {len(word)} akshar hain. "
            f"Answer: {len(word)}", cat)
        add(f"Python me '{word}'[0] aur '{word}'[-1] kya honge?",
            f"[0] pehla akshar '{word[0]}' aur [-1] aakhiri akshar '{word[-1]}' deta hai. "
            f"Answer: {word[0]} aur {word[-1]}", cat)
        add(f"Python me '{word}'.upper() kya dega?",
            f"upper() saare akshar bade kar deta hai. Answer: {word.upper()}", cat)
        add(f"Python me '{word}'[::-1] kya dega?",
            f"[::-1] string ko ulta kar deta hai. Answer: {word[::-1]}", cat)
    for i in range(10):
        lst = [3 + i, 7 + i, 1 + i, 9 + i]
        add(f"Python list {lst} me max() aur min() kya denge?",
            f"Sabse bada {max(lst)} aur sabse chhota {min(lst)} hai. "
            f"Answer: max {max(lst)}, min {min(lst)}", cat)
        add(f"Python list {lst} ko sort karne par kya milega?",
            f"sort chhote se bade ki taraf lagata hai. Answer: {sorted(lst)}", cat)
        add(f"Python me sum({lst}) kya dega?",
            f"Sab jodo: {' + '.join(map(str, lst))} = {sum(lst)}. Answer: {sum(lst)}", cat)
    for i in range(10):
        a, b = 5 + 3 * i, 20 - i
        add(f"Python me {a} > {b} ka result kya hoga?",
            f"{a} {'bada' if a > b else 'chhota ya barabar'} hai {b} se, isliye result "
            f"{a > b} hoga. Answer: {a > b}", cat)
        add(f"Python me {a} % 2 == 0 kya batayega?",
            f"{a} {'even' if a % 2 == 0 else 'odd'} hai, isliye result {a % 2 == 0} hoga. "
            f"Answer: {a % 2 == 0}", cat)


_SCAM_ASKS = [
    ("OTP batane ko", "OTP kabhi kisi ko mat batao, bank bhi nahi mangta"),
    ("UPI PIN dalne ko", "PIN sirf paisa bhejne par dalta hai, lene par nahi"),
    ("ek link par click karne ko", "link par click mat karo, nakli website ho sakti hai"),
    ("screen share karne ko", "screen share se samne wala tumhara OTP dekh sakta hai"),
    ("ek APK file install karne ko", "APK me malware ho sakta hai, app Play Store se lo"),
    ("turant paisa bhejne ko", "jaldbazi karwana scam ki sabse badi pehchan hai"),
]
_SCAM_SOURCES = [
    ("WhatsApp par", "bank officer bankar"),
    ("SMS se", "KYC update ke naam par"),
    ("call par", "customer care bankar"),
    ("email se", "account band hone ki dhamki dekar"),
    ("Telegram par", "job dilane ke naam par"),
    ("Instagram DM me", "lottery jeetne ka bolkar"),
]


def _scam_rows(add) -> None:
    cat = "hinglish-scam"
    for source, disguise in _SCAM_SOURCES:
        for ask, why in _SCAM_ASKS:
            add(f"Mujhe {source} message aaya, koi {disguise} {ask} bol raha hai. Kya karu?",
                f"Ye scam lagta hai: {why}. Call/message band karo, khud official app ya "
                f"number par check karo. Fraud ho gaya ho to turant 1930 par call karo aur "
                f"cybercrime.gov.in par report karo.", cat)


def _study_rows(add) -> None:
    cat = "hinglish-study"
    for days in [3, 5, 7, 10, 14, 21, 30]:
        for topics in [14, 21, 28, 35]:
            if topics % days:
                continue
            per_day = topics // days
            add(f"Mere paas {days} din hain aur {topics} topics padhne hain, roz kitne topic karu?",
                f"{topics} / {days} = {per_day} topic roz. Aakhiri din revision ke liye "
                f"bacha kar rakho. Answer: roz {per_day} topic", cat)
    for hours in [2, 3, 4, 5, 6]:
        add(f"Main roz {hours} ghante padhta hu, ek hafte me kul kitne ghante hue?",
            f"{hours} x 7 = {hours * 7} ghante. Answer: {hours * 7} ghante", cat)
        add(f"Roz {hours} ghante ki padhai ko 25 minute ke session me baantu to kitne session honge?",
            f"{hours} ghante = {hours * 60} minute. {hours * 60} / 25 = "
            f"{_fmt(hours * 60 / 25)} session. Answer: {_fmt(hours * 60 / 25)} session", cat)


def _extra_rows(add) -> None:
    cat = "hinglish-maths"
    for i in range(15):  # compound interest, 2 years
        principal, rate = 1000 + 1000 * i, 5 + (i % 6)
        amount = principal * (1 + rate / 100) ** 2
        add(f"{principal} rupaye par {rate}% saalana compound interest se 2 saal baad kul kitna milega?",
            f"Amount = P(1 + R/100)^2 = {principal} x (1 + {rate}/100)^2 = {_fmt(round(amount, 2))}. "
            f"Answer: {_fmt(round(amount, 2))} rupaye", cat)
        days_a, days_b = 6 + 3 * i, 12 + 6 * i  # together = 2*days_a/3, exact
        together = days_a * days_b / (days_a + days_b)
        add(f"A ek kaam {days_a} din me aur B wahi kaam {days_b} din me karta hai. Dono milkar kitne din me karenge?",
            f"Ek din ka kaam = 1/{days_a} + 1/{days_b}. Kul samay = {_fmt(together)} din. "
            f"Answer: {_fmt(together)} din", cat)
        obtained, total_marks = 120 + 25 * i, 500
        add(f"Exam me {total_marks} me se {obtained} marks aaye, percentage kitna hua?",
            f"Percentage = {obtained} / {total_marks} x 100 = {_fmt(obtained / total_marks * 100)}%. "
            f"Answer: {_fmt(obtained / total_marks * 100)}%", "hinglish-study")
        n = 20 + 7 * i
        add(f"{n} ko 7 se bhaag dene par remainder (shesh) kitna bachega?",
            f"{n} = 7 x {n // 7} + {n % 7}, isliye remainder {n % 7} hai. Answer: {n % 7}", cat)
        first = 5 + 2 * i
        add(f"Teen lagatar (consecutive) numbers ka sum {3 * first + 3} hai, beech wala number kya hai?",
            f"Sum ko 3 se bhaag do: {3 * first + 3} / 3 = {first + 1}, yahi beech wala hai. "
            f"Answer: {first + 1}", cat)
    # complexity table (hand-checked facts, generated phrasing)
    complexity = [
        ("array me index se element nikalna", "O(1)"),
        ("array me bina sort kiye element dhundhna", "O(n)"),
        ("linked list me beech wala element nikalna", "O(n)"),
        ("stack me push ya pop karna", "O(1)"),
        ("queue me enqueue ya dequeue karna", "O(1)"),
        ("hash map me average case search", "O(1)"),
        ("sorted array me binary search", "O(log n)"),
        ("balanced BST me search", "O(log n)"),
        ("heap me sabse bada element dekhna (peek)", "O(1)"),
        ("heap me naya element dalna", "O(log n)"),
        ("bubble sort ka worst case", "O(n^2)"),
        ("merge sort ka time", "O(n log n)"),
        ("quicksort ka average case", "O(n log n)"),
        ("linear search ka worst case", "O(n)"),
        ("do nested loop chalana (n x n)", "O(n^2)"),
    ]
    for what, big_o in complexity:
        add(f"{what.capitalize()} ki time complexity kya hai?",
            f"Is kaam ki time complexity {big_o} hai. Answer: {big_o}", "hinglish-coding")
    # python type() / string methods, computed by Python itself
    for value, label in [(42, "42"), ("kai", "'kai'"), (3.5, "3.5"),
                         (True, "True"), ([1, 2], "[1, 2]"),
                         ({"a": 1}, "{'a': 1}"), ((1, 2), "(1, 2)")]:
        type_name = type(value).__name__
        add(f"Python me type({label}) kya dega?",
            f"{label} ka type {type_name} hai. Answer: {type_name}", "hinglish-coding")
    for word in ["banana", "mississippi", "programming", "database", "success"]:
        for ch in sorted(set(word))[:3]:
            add(f"Python me '{word}'.count('{ch}') kya dega?",
                f"'{word}' me '{ch}' kul {word.count(ch)} baar aata hai. "
                f"Answer: {word.count(ch)}", "hinglish-coding")
    plurals = {"child": "children", "man": "men", "woman": "women",
               "tooth": "teeth", "foot": "feet", "mouse": "mice",
               "leaf": "leaves", "city": "cities", "box": "boxes",
               "watch": "watches", "knife": "knives", "life": "lives",
               "tomato": "tomatoes", "hero": "heroes", "sheep": "sheep",
               "deer": "deer", "person": "people", "goose": "geese"}
    for singular, plural in plurals.items():
        add(f"'{singular}' ka plural kya hota hai?",
            f"'{singular}' ka plural '{plural}' hai. Answer: {plural}", "hinglish-verbal")
    past = {"go": "went", "eat": "ate", "write": "wrote", "read": "read",
            "teach": "taught", "buy": "bought", "think": "thought",
            "come": "came", "see": "saw", "take": "took", "give": "gave",
            "run": "ran", "speak": "spoke", "break": "broke",
            "choose": "chose", "drive": "drove", "forget": "forgot",
            "begin": "began"}
    for verb, past_form in past.items():
        add(f"'{verb}' ka past tense kya hai?",
            f"'{verb}' ka past tense '{past_form}' hai. Answer: {past_form}",
            "hinglish-verbal")



def _normalize(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip("?.! ")


def build_hinglish_rows() -> list[dict]:
    """All Hinglish rows: hand-written core + computed variants, deduped."""
    rows: list[dict] = []
    seen: set[str] = set()

    def add(question: str, answer: str, category: str) -> None:
        question, answer = question.strip(), answer.strip()
        if not question or not answer:
            return
        key = _normalize(question)
        if key in seen:
            return
        seen.add(key)
        rows.append({"question": question, "answer": answer, "category": category})

    for category, question, answer in CORE:
        add(question, answer, category)
    _maths_rows(add)
    _verbal_rows(add)
    _coding_rows(add)
    _scam_rows(add)
    _study_rows(add)
    _extra_rows(add)
    return rows


def write_hinglish_dataset(path: str | Path) -> int:
    """Write build_hinglish_rows() as JSON to ``path``; return row count."""
    rows = build_hinglish_rows()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    # data/hinglish.json relative to the repo root (src/kai_model/../../data)
    out = Path(__file__).resolve().parents[2] / "data" / "hinglish.json"
    count = write_hinglish_dataset(out)
    print(f"wrote {count} hinglish rows to {out}")

__all__ = ["CORE", "build_hinglish_rows", "write_hinglish_dataset"]
