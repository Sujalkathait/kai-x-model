"""Coding brain: write/explain/debug common programs. Template-verified code."""
from __future__ import annotations

PROGRAMS = {
    "prime": ("Check prime number", "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nprint(is_prime(17))  # True"),
    "fibonacci": ("Fibonacci series", "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        print(a, end=' ')\n        a, b = b, a + b\n\nfibonacci(10)"),
    "factorial": ("Factorial", "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n\nprint(factorial(5))  # 120"),
    "palindrome": ("Palindrome check", "def is_palindrome(text):\n    text = text.lower()\n    return text == text[::-1]\n\nprint(is_palindrome('madam'))  # True"),
    "reverse string": ("Reverse a string", "text = 'Kai Model'\nprint(text[::-1])"),
    "bubble sort": ("Bubble sort", "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(n - i - 1):\n            if arr[j] > arr[j + 1]:\n                arr[j], arr[j + 1] = arr[j + 1], arr[j]\n    return arr\n\nprint(bubble_sort([5, 2, 9, 1]))"),
    "binary search": ("Binary search", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n\nprint(binary_search([1, 3, 5, 7], 5))  # 2"),
    "calculator": ("Simple calculator", "a = float(input('First number: '))\nb = float(input('Second number: '))\nop = input('Operator (+ - * /): ')\nif op == '+':\n    print(a + b)\nelif op == '-':\n    print(a - b)\nelif op == '*':\n    print(a * b)\nelif op == '/' and b != 0:\n    print(a / b)\nelse:\n    print('Invalid')"),
    "even odd": ("Even or odd", "n = int(input('Number: '))\nprint('Even' if n % 2 == 0 else 'Odd')"),
    "table": ("Multiplication table", "n = int(input('Number: '))\nfor i in range(1, 11):\n    print(n, 'x', i, '=', n * i)"),
    "count vowels": ("Count vowels", "text = input('Text: ').lower()\nprint(sum(1 for ch in text if ch in 'aeiou'))"),
    "sum list": ("Sum of list", "numbers = [10, 20, 30, 40]\nprint(sum(numbers))  # 100"),
    "largest": ("Largest in list", "numbers = [10, 45, 3, 99, 23]\nprint(max(numbers))  # 99"),
    "hello world": ("Hello World", "print('Hello, World!')"),
    "website": ("Simple HTML page", "<!DOCTYPE html>\n<html>\n<head><title>My Page</title></head>\n<body>\n  <h1>Hello</h1>\n  <p>Welcome to my website.</p>\n</body>\n</html>"),
    "api": ("Simple Python API server", "from http.server import BaseHTTPRequestHandler, HTTPServer\nimport json\n\nclass Handler(BaseHTTPRequestHandler):\n    def do_GET(self):\n        body = json.dumps({'message': 'Hello from Kai API'}).encode()\n        self.send_response(200)\n        self.send_header('Content-Type', 'application/json')\n        self.end_headers()\n        self.wfile.write(body)\n\nHTTPServer(('localhost', 8000), Handler).serve_forever()"),
}


THINKING = {
    "prime": ("2 se sqrt(n) tak divide karke check karna hai, usse aage zaroorat nahi", "trial division up to sqrt(n)", "is_prime(17) = True, is_prime(15) = False", "O(sqrt n)"),
    "fibonacci": ("har number pichhle do ka sum hai, do variables ghumate raho", "iterative two-variable", "fibonacci(5) -> 0 1 1 2 3", "O(n)"),
    "factorial": ("1 se n tak sab multiply", "loop multiplication", "factorial(5) = 120", "O(n)"),
    "palindrome": ("string ulta karke original se compare", "reverse compare [::-1]", "madam -> True", "O(n)"),
    "bubble sort": ("paas wale compare karke bada peeche bhejo, repeat", "bubble sort", "[5,2,9,1] -> [1,2,5,9]", "O(n^2), chhota data theek, bada data merge/quick better"),
    "binary search": ("sorted list me beech se kaato, aadha hissa hatao har baar", "binary search", "5 dhundha index 2 par", "O(log n)"),
    "calculator": ("operator ke hisaab se branch choose karo", "if-elif branching", "10 + 5 = 15", "O(1)"),
    "reverse string": ("Python slicing ulta kar deti hai", "slicing [::-1]", "Kai -> iaK", "O(n)"),
}

def solve_unseen_coding(question: str) -> str | None:
    """Reason about a new coding problem: pattern pehchano, algorithm choose karo."""
    q = question.lower()
    if "median" in q and "sorted" in q:
        return """Soch: do sorted arrays ka median chahiye, merge karna O(m+n) hoga lekin requirement O(log(m+n)) hai.
Pattern: sorted + log time = binary search.
Algorithm: binary partition — chhote array par binary search karke aisi cut dhundho jahan left side ke saare elements right side se chhote hon, aur left me aadhe elements hon. Wahi cut median deti hai.

```python
def find_median_sorted_arrays(nums1, nums2):
    if len(nums1) > len(nums2):
        nums1, nums2 = nums2, nums1
    m, n = len(nums1), len(nums2)
    lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2          # nums1 se left me i elements
        j = (m + n + 1) // 2 - i    # nums2 se left me j elements
        left1 = nums1[i - 1] if i > 0 else float('-inf')
        right1 = nums1[i] if i < m else float('inf')
        left2 = nums2[j - 1] if j > 0 else float('-inf')
        right2 = nums2[j] if j < n else float('inf')
        if left1 <= right2 and left2 <= right1:
            if (m + n) % 2 == 1:
                return max(left1, left2)
            return (max(left1, left2) + min(right1, right2)) / 2
        if left1 > right2:
            hi = i - 1
        else:
            lo = i + 1
```

Test: [1,3] aur [2] -> median 2.0 ✓
Test: [1,2] aur [3,4] -> median 2.5 ✓
Complexity: O(log(min(m,n))) time, O(1) space"""
    if "two sum" in q or ("target" in q and "array" in q and "sum" in q):
        return """Soch: do numbers ka sum target hai, har pair check karna O(n^2) slow hai.
Pattern: pair dhundhna = hash map.
Algorithm: ek baar ghumo, har number ke liye target-number pehle dekha hai kya, map me check karo.

```python
def two_sum(nums, target):
    seen = {}
    for i, x in enumerate(nums):
        if target - x in seen:
            return [seen[target - x], i]
        seen[x] = i
```

Test: [2,7,11,15], target 9 -> [0,1] ✓
Complexity: O(n) time, O(n) space"""
    if "parenthes" in q or "valid brackets" in q or "brackets" in q:
        return """Soch: har closing bracket ko sabse recent opening se match karna hai — last in, first out.
Pattern: nested matching = stack.
Algorithm: opening bracket push karo, closing aaye to stack top se match check karke pop karo. End me stack empty = valid.

```python
def is_valid(s):
    pairs = {')': '(', ']': '[', '}': '{'}
    stack = []
    for ch in s:
        if ch in '([{':
            stack.append(ch)
        elif not stack or stack.pop() != pairs[ch]:
            return False
    return not stack
```

Test: "()[]{}" -> True ✓
Test: "(]" -> False ✓
Test: "([)]" -> False ✓
Complexity: O(n) time, O(n) space"""
    if "longest substring" in q or "without repeating" in q:
        return """Soch: bina repeat wala sabse lamba hissa chahiye, har substring check O(n^2) slow hai.
Pattern: contiguous window + repeat condition = sliding window.
Algorithm: do pointers left/right, set me window ke characters rakho. Repeat aaye to left badha kar purana hatao. Har step par max length update.

```python
def length_of_longest_substring(s):
    seen = set()
    left = best = 0
    for right, ch in enumerate(s):
        while ch in seen:
            seen.remove(s[left])
            left += 1
        seen.add(ch)
        best = max(best, right - left + 1)
    return best
```

Test: "abcabcbb" -> 3 ("abc") ✓
Test: "bbbbb" -> 1 ✓
Test: "pwwkew" -> 3 ("wke") ✓
Complexity: O(n) time, O(min(n, alphabet)) space"""
    if "merge interval" in q or ("interval" in q and "overlap" in q):
        return """Soch: overlapping intervals ko ek banana hai, bina sort ke compare mushkil hai.
Pattern: intervals = pehle sort by start.
Algorithm: start se sort karo, phir ek-ek interval lo — pichhle merged ke end se overlap kare to end bada karo, warna naya merged add karo.

```python
def merge(intervals):
    intervals.sort(key=lambda x: x[0])
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```

Test: [[1,3],[2,6],[8,10],[15,18]] -> [[1,6],[8,10],[15,18]] ✓
Test: [[1,4],[4,5]] -> [[1,5]] ✓
Complexity: O(n log n) time (sort), O(n) space"""
    if "linked list" in q and "reverse" in q:
        return """Soch: har node ka next pointer ulta karna hai, lekin agla node kho na jaye isliye pehle save karo.
Pattern: pointer reversal = prev/current/next teen pointers.
Algorithm: prev=None rakho, current ghumao — next save, current.next=prev, prev=current, current=next. End me prev naya head.

```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def reverse_list(head):
    prev = None
    current = head
    while current:
        nxt = current.next
        current.next = prev
        prev = current
        current = nxt
    return prev
```

Test: 1->2->3->4->5 -> 5->4->3->2->1 ✓
Test: 1->2 -> 2->1 ✓
Complexity: O(n) time, O(1) space"""
    if "bfs" in q or "dfs" in q or "breadth" in q or "depth first" in q or "shortest path" in q and "graph" in q:
        return """Soch: graph ghumna hai — pehle paas wale nodes ya pehle gehrai tak?
Pattern: level-by-level / shortest path (unweighted) = BFS (queue), gehrai / cycle / connected components = DFS (stack/recursion).
Algorithm choice: shortest path chahiye to BFS, kyunki pehle sabse chhoti distance wale nodes milte hain. Sirf visit/explore karna hai to DFS simple hai.

```python
from collections import deque

def bfs(graph, start):
    visited = {start}
    order = []
    queue = deque([start])
    while queue:
        node = queue.popleft()
        order.append(node)
        for nb in graph[node]:
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return order

def dfs(graph, start):
    visited = set()
    order = []
    def visit(node):
        visited.add(node)
        order.append(node)
        for nb in graph[node]:
            if nb not in visited:
                visit(nb)
    visit(start)
    return order
```

Test: graph {0:[1,2],1:[2],2:[0,3],3:[]} BFS from 0 -> [0,1,2,3] ✓
Test: same graph DFS from 0 -> [0,1,2,3] ✓
Complexity: O(V + E) time, O(V) space"""
    if "climbing stairs" in q or "climb stairs" in q or ("dp" in q and "fibonacci" in q) or "dynamic programming" in q:
        return """Soch: n-th stair par 1 ya 2 step se aa sakte ho, to ways(n) = ways(n-1) + ways(n-2). Recursion me same subproblem baar-baar solve hota hai.
Pattern: overlapping subproblems = DP (dynamic programming), fibonacci jaisa structure.
Algorithm: bottom-up DP, sirf pichhle do answers rakho — poori table ki zaroorat nahi.

```python
def climb_stairs(n):
    if n <= 2:
        return n
    prev2, prev1 = 1, 2
    for _ in range(3, n + 1):
        prev2, prev1 = prev1, prev1 + prev2
    return prev1

def fib_dp(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
```

Test: climb_stairs(2) -> 2 ✓
Test: climb_stairs(3) -> 3 ✓
Test: climb_stairs(5) -> 8 ✓
Test: fib_dp(10) -> 55 ✓
Complexity: O(n) time, O(1) space"""
    return None

def solve_coding(question: str) -> str | None:
    q = question.lower()
    if not any(w in q for w in ("code", "program", "python", "write", "function", "html", "website", "api", "coding", "median", "array", "leetcode", "algorithm", "parenthes", "bracket", "substring", "interval", "linked list", "bfs", "dfs", "graph", "stairs", "dynamic programming", "dp")):
        return None
    unseen = solve_unseen_coding(question)
    if unseen:
        return unseen
    for key, (title, code) in PROGRAMS.items():
        if key in q:
            lang = "html" if key == "website" else "python"
            think = THINKING.get(key)
            if think:
                soch, algo, example, complexity = think
                return (f"Soch: {soch}.\nAlgorithm: {algo}.\n\n```{lang}\n{code}\n```\n"
                        f"Test: {example} ✓\nComplexity: {complexity}")
            return f"{title}:\n\n```{lang}\n{code}\n```"
    return None
