"""Builds evaluation/v6/zx_code_50.jsonl: 50 small hand-written Python tasks.
Each task = prompt (signature + docstring, what the model sees), reference solution body
(only used to validate the harness), and assert tests. Written for ZYRNEXA 2026-11-19."""
import json
from pathlib import Path

T = [
 ("add", "a, b", "Return the sum of a and b.", "return a + b", ["add(2, 3) == 5", "add(-1, 1) == 0"]),
 ("is_even", "n", "Return True if n is even.", "return n % 2 == 0", ["is_even(4)", "not is_even(7)", "is_even(0)"]),
 ("maximum", "nums", "Return the largest number in the list nums.", "return max(nums)", ["maximum([1, 5, 3]) == 5", "maximum([-2, -9]) == -2"]),
 ("reverse_string", "s", "Return the string s reversed.", "return s[::-1]", ["reverse_string('abc') == 'cba'", "reverse_string('') == ''"]),
 ("count_vowels", "s", "Return how many vowels (a, e, i, o, u, any case) are in s.", "return sum(c in 'aeiouAEIOU' for c in s)", ["count_vowels('Hello World') == 3", "count_vowels('xyz') == 0"]),
 ("factorial", "n", "Return n! for a non-negative integer n.", "r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r", ["factorial(0) == 1", "factorial(5) == 120"]),
 ("fibonacci", "n", "Return the n-th Fibonacci number, with fibonacci(0) == 0 and fibonacci(1) == 1.", "a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a", ["fibonacci(0) == 0", "fibonacci(1) == 1", "fibonacci(10) == 55"]),
 ("is_palindrome", "s", "Return True if s reads the same forwards and backwards.", "return s == s[::-1]", ["is_palindrome('racecar')", "not is_palindrome('abc')"]),
 ("sum_list", "nums", "Return the sum of all numbers in nums.", "return sum(nums)", ["sum_list([1, 2, 3]) == 6", "sum_list([]) == 0"]),
 ("average", "nums", "Return the average of a non-empty list of numbers.", "return sum(nums) / len(nums)", ["average([1, 2, 3]) == 2", "average([5]) == 5"]),
 ("square_all", "nums", "Return a new list with every number squared.", "return [x * x for x in nums]", ["square_all([1, 2, 3]) == [1, 4, 9]", "square_all([]) == []"]),
 ("filter_positive", "nums", "Return only the numbers greater than zero, keeping their order.", "return [x for x in nums if x > 0]", ["filter_positive([-1, 2, 0, 5]) == [2, 5]"]),
 ("word_count", "text", "Return the number of whitespace-separated words in text.", "return len(text.split())", ["word_count('hello big world') == 3", "word_count('') == 0"]),
 ("capitalize_words", "text", "Return text with the first letter of every word in upper case.", "return ' '.join(w[:1].upper() + w[1:] for w in text.split(' '))", ["capitalize_words('hello world') == 'Hello World'"]),
 ("is_prime", "n", "Return True if n is a prime number.", "if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True", ["is_prime(2)", "is_prime(13)", "not is_prime(1)", "not is_prime(15)"]),
 ("gcd", "a, b", "Return the greatest common divisor of two positive integers.", "while b:\n        a, b = b, a % b\n    return a", ["gcd(12, 18) == 6", "gcd(7, 5) == 1"]),
 ("remove_duplicates", "items", "Return items without duplicates, keeping the first occurrence order.", "seen, out = set(), []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out", ["remove_duplicates([1, 2, 1, 3, 2]) == [1, 2, 3]"]),
 ("flatten", "lists", "Flatten a list of lists into a single list.", "return [x for sub in lists for x in sub]", ["flatten([[1, 2], [3], []]) == [1, 2, 3]"]),
 ("char_frequency", "s", "Return a dict mapping each character in s to how many times it appears.", "d = {}\n    for c in s:\n        d[c] = d.get(c, 0) + 1\n    return d", ["char_frequency('aab') == {'a': 2, 'b': 1}"]),
 ("celsius_to_fahrenheit", "c", "Convert a temperature from Celsius to Fahrenheit.", "return c * 9 / 5 + 32", ["celsius_to_fahrenheit(0) == 32", "celsius_to_fahrenheit(100) == 212"]),
 ("clamp", "x, low, high", "Return x limited to the range [low, high].", "return max(low, min(x, high))", ["clamp(5, 0, 10) == 5", "clamp(-3, 0, 10) == 0", "clamp(99, 0, 10) == 10"]),
 ("last_element", "items", "Return the last element of items, or None if items is empty.", "return items[-1] if items else None", ["last_element([1, 2, 3]) == 3", "last_element([]) is None"]),
 ("count_occurrences", "items, target", "Return how many times target appears in items.", "return items.count(target)", ["count_occurrences([1, 2, 1], 1) == 2", "count_occurrences([], 5) == 0"]),
 ("merge_dicts", "a, b", "Return a new dict with keys from a and b; values from b win on conflicts.", "r = dict(a)\n    r.update(b)\n    return r", ["merge_dicts({'x': 1}, {'x': 2, 'y': 3}) == {'x': 2, 'y': 3}"]),
 ("sort_by_length", "words", "Return the words sorted from shortest to longest.", "return sorted(words, key=len)", ["sort_by_length(['ccc', 'a', 'bb']) == ['a', 'bb', 'ccc']"]),
 ("digits_sum", "n", "Return the sum of the decimal digits of a non-negative integer n.", "return sum(int(d) for d in str(n))", ["digits_sum(123) == 6", "digits_sum(0) == 0"]),
 ("is_anagram", "a, b", "Return True if strings a and b are anagrams of each other.", "return sorted(a) == sorted(b)", ["is_anagram('listen', 'silent')", "not is_anagram('abc', 'abd')"]),
 ("chunk", "items, size", "Split items into consecutive lists of length size (the last may be shorter).", "return [items[i:i + size] for i in range(0, len(items), size)]", ["chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]"]),
 ("power_of_two", "n", "Return True if n is a positive power of two.", "return n > 0 and n & (n - 1) == 0", ["power_of_two(8)", "not power_of_two(6)", "not power_of_two(0)"]),
 ("index_of", "items, target", "Return the index of target in items, or -1 if it is missing.", "return items.index(target) if target in items else -1", ["index_of([4, 5, 6], 5) == 1", "index_of([], 1) == -1"]),
 ("strip_whitespace", "lines", "Return a list with leading and trailing whitespace removed from each line.", "return [l.strip() for l in lines]", ["strip_whitespace([' a ', 'b  ']) == ['a', 'b']"]),
 ("min_max", "nums", "Return a tuple (smallest, largest) of a non-empty list.", "return (min(nums), max(nums))", ["min_max([3, 1, 2]) == (1, 3)"]),
 ("count_words", "text", "Return a dict mapping each lowercase word in text to its count.", "d = {}\n    for w in text.lower().split():\n        d[w] = d.get(w, 0) + 1\n    return d", ["count_words('a B a') == {'a': 2, 'b': 1}"]),
 ("second_largest", "nums", "Return the second largest distinct number in nums.", "return sorted(set(nums))[-2]", ["second_largest([1, 3, 2, 3]) == 2"]),
 ("binary_search", "items, target", "Return the index of target in the sorted list items, or -1.", "lo, hi = 0, len(items) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if items[mid] == target:\n            return mid\n        if items[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1", ["binary_search([1, 3, 5, 7], 5) == 2", "binary_search([1, 3], 4) == -1"]),
 ("read_lines", "path", "Return the lines of the text file at path without trailing newlines.", "with open(path, encoding='utf-8') as f:\n        return f.read().splitlines()", ["open('t.txt', 'w').write('a\\nb\\n') and read_lines('t.txt') == ['a', 'b']"]),
 ("write_text", "path, text", "Write text to the file at path, replacing any existing content.", "with open(path, 'w', encoding='utf-8') as f:\n        f.write(text)", ["write_text('w.txt', 'hi') is None and open('w.txt').read() == 'hi'"]),
 ("parse_csv_line", "line", "Split a simple comma-separated line into a list of stripped fields.", "return [p.strip() for p in line.split(',')]", ["parse_csv_line('a, b ,c') == ['a', 'b', 'c']"]),
 ("safe_divide", "a, b", "Return a / b, or None when b is zero.", "return None if b == 0 else a / b", ["safe_divide(6, 3) == 2", "safe_divide(1, 0) is None"]),
 ("is_valid_port", "port", "Return True if port is an integer TCP port number between 1 and 65535.", "return isinstance(port, int) and 1 <= port <= 65535", ["is_valid_port(443)", "not is_valid_port(0)", "not is_valid_port(70000)"]),
 ("is_valid_ipv4", "addr", "Return True if addr is a dotted-quad IPv4 address like '192.168.0.1'.", "parts = addr.split('.')\n    if len(parts) != 4:\n        return False\n    return all(p.isdigit() and 0 <= int(p) <= 255 and str(int(p)) == p for p in parts)", ["is_valid_ipv4('192.168.0.1')", "not is_valid_ipv4('256.1.1.1')", "not is_valid_ipv4('1.2.3')", "not is_valid_ipv4('01.2.3.4')"]),
 ("mask_password", "password", "Return a string of '*' characters with the same length as password.", "return '*' * len(password)", ["mask_password('abc') == '***'", "mask_password('') == ''"]),
 ("strong_password", "pw", "Return True if pw has at least 8 characters, a digit, an upper-case and a lower-case letter.", "return len(pw) >= 8 and any(c.isdigit() for c in pw) and any(c.isupper() for c in pw) and any(c.islower() for c in pw)", ["strong_password('Abcdefg1')", "not strong_password('abcdefg1')", "not strong_password('Ab1')"]),
 ("escape_html", "text", "Escape &, <, > and double quotes in text for safe HTML output.", "return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\"', '&quot;')", ["escape_html('<a href=\"x\">&</a>') == '&lt;a href=&quot;x&quot;&gt;&amp;&lt;/a&gt;'"]),
 ("sha256_hex", "data", "Return the SHA-256 hex digest of the bytes data.", "import hashlib\n    return hashlib.sha256(data).hexdigest()", ["sha256_hex(b'abc') == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'"]),
 ("extract_emails", "text", "Return all email addresses found in text, in order.", "import re\n    return re.findall(r'[\\w.+-]+@[\\w-]+\\.[\\w.]+', text)", ["extract_emails('mail a@b.com or c.d@e.org') == ['a@b.com', 'c.d@e.org']"]),
 ("count_failed_logins", "log_lines", "Return how many lines contain the phrase 'Failed password'.", "return sum('Failed password' in l for l in log_lines)", ["count_failed_logins(['Failed password for root', 'Accepted password', 'Failed password for bob']) == 2"]),
 ("parse_query", "query", "Parse a URL query string like 'a=1&b=2' into a dict of strings.", "out = {}\n    for pair in query.split('&'):\n        if '=' in pair:\n            k, v = pair.split('=', 1)\n            out[k] = v\n    return out", ["parse_query('a=1&b=2') == {'a': '1', 'b': '2'}", "parse_query('') == {}"]),
 ("rot13", "text", "Apply the ROT13 letter substitution to text, keeping case and non-letters.", "out = []\n    for c in text:\n        if 'a' <= c <= 'z':\n            out.append(chr((ord(c) - 97 + 13) % 26 + 97))\n        elif 'A' <= c <= 'Z':\n            out.append(chr((ord(c) - 65 + 13) % 26 + 65))\n        else:\n            out.append(c)\n    return ''.join(out)", ["rot13('Hello!') == 'Uryyb!'", "rot13(rot13('abc')) == 'abc'"]),
 ("top_ips", "log_lines, n", "Each line starts with an IP address. Return the n most frequent IPs, most frequent first.", "from collections import Counter\n    return [ip for ip, _ in Counter(l.split()[0] for l in log_lines if l.split()).most_common(n)]", ["top_ips(['1.1.1.1 GET', '2.2.2.2 GET', '1.1.1.1 POST'], 1) == ['1.1.1.1']"]),
]
assert len(T) == 50, len(T)
out = Path(__file__).with_name("zx_code_50.jsonl")
with out.open("w", encoding="utf-8") as f:
    for name, args, doc, body, tests in T:
        prompt = f'def {name}({args}):\n    """{doc}"""\n'
        f.write(json.dumps({"id": f"zx/{name}", "prompt": prompt, "solution": "    " + body + "\n",
                            "tests": tests, "entry_point": name}) + "\n")
print(f"wrote {len(T)} tasks to {out}")
