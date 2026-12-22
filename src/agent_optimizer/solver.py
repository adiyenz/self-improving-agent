"""Reference implementations used by the simulated backend.

``CORRECT`` holds one known-good implementation per ``solution_key``.
``NAIVE`` holds the *partial* implementation a non-planning agent tends
to produce for multi-step tasks (it does the first step and stops).

The backend never shows these to the agent: it uses them to decide what
a given configuration would plausibly generate, then the generated code
is executed for real by the evaluator. ``__NAME__`` is replaced with
the task's function name.
"""

from __future__ import annotations

CORRECT: dict[str, str] = {
    "sum_evens": "def __NAME__(nums):\n    return sum(n for n in nums if n % 2 == 0)",
    "count_vowels": "def __NAME__(s):\n    return sum(1 for c in s if c in 'aeiouAEIOU')",
    "is_palindrome": "def __NAME__(s):\n    t = s.lower()\n    return t == t[::-1]",
    "reverse_string": "def __NAME__(s):\n    return s[::-1]",
    "factorial": "def __NAME__(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result",
    "is_prime": "def __NAME__(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
    "second_largest": "def __NAME__(nums):\n    unique = sorted(set(nums), reverse=True)\n    return unique[1]",
    "flatten_list": "def __NAME__(lst):\n    out = []\n    for item in lst:\n        if isinstance(item, list):\n            out.extend(__NAME__(item))\n        else:\n            out.append(item)\n    return out",
    "unique_sorted": "def __NAME__(nums):\n    return sorted(set(nums))",
    "fizzbuzz": "def __NAME__(n):\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            out.append('FizzBuzz')\n        elif i % 3 == 0:\n            out.append('Fizz')\n        elif i % 5 == 0:\n            out.append('Buzz')\n        else:\n            out.append(i)\n    return out",
    "count_words": "def __NAME__(s):\n    return len(s.split())",
    "sum_digits": "def __NAME__(n):\n    return sum(int(d) for d in str(abs(n)))",
    "merge_sorted": "def __NAME__(a, b):\n    return sorted(a + b)",
    "dedup_preserve_order": "def __NAME__(nums):\n    seen, out = set(), []\n    for n in nums:\n        if n not in seen:\n            seen.add(n)\n            out.append(n)\n    return out",
    "celsius_to_fahrenheit": "def __NAME__(c):\n    return c * 9 / 5 + 32",
    "count_unique": "def __NAME__(nums):\n    return len(set(nums))",
    "capitalize_words": "def __NAME__(s):\n    return ' '.join(w.capitalize() for w in s.split())",
    "average": "def __NAME__(nums):\n    return sum(nums) / len(nums)",
    "is_anagram": "def __NAME__(a, b):\n    return sorted(a) == sorted(b)",
    "sum_of_squares": "def __NAME__(nums):\n    return sum(n * n for n in nums)",
    # held-out operations
    "product_list": "def __NAME__(nums):\n    result = 1\n    for n in nums:\n        result *= n\n    return result",
    "longest_word": "def __NAME__(s):\n    words = s.split()\n    return max(words, key=len) if words else ''",
    "count_occurrences": "def __NAME__(nums, value):\n    return nums.count(value)",
    "is_power_of_two": "def __NAME__(n):\n    return n > 0 and (n & (n - 1)) == 0",
    "remove_vowels": "def __NAME__(s):\n    return ''.join(c for c in s if c not in 'aeiouAEIOU')",
    "median": "def __NAME__(nums):\n    s = sorted(nums)\n    mid = len(s) // 2\n    if len(s) % 2:\n        return float(s[mid])\n    return (s[mid - 1] + s[mid]) / 2",
    "rotate_list": "def __NAME__(nums, k):\n    if not nums:\n        return []\n    k %= len(nums)\n    return nums[-k:] + nums[:-k] if k else list(nums)",
    "capitalize_first": "def __NAME__(s):\n    return s[:1].upper() + s[1:] if s else s",
    "gcd": "def __NAME__(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
    "is_sorted_ascending": "def __NAME__(nums):\n    return all(nums[i] <= nums[i + 1] for i in range(len(nums) - 1))",
}

# Partial ("did only the first step") implementations for multi_step tasks.
NAIVE: dict[str, str] = {
    "second_largest": "def __NAME__(nums):\n    return max(nums)",  # forgot: distinct + second
    "flatten_list": "def __NAME__(lst):\n    out = []\n    for item in lst:\n        if isinstance(item, list):\n            out.extend(item)\n        else:\n            out.append(item)\n    return out",  # one level only
    "unique_sorted": "def __NAME__(nums):\n    return sorted(nums)",  # forgot: deduplicate
    "fizzbuzz": "def __NAME__(n):\n    return ['Fizz' if i % 3 == 0 else i for i in range(1, n + 1)]",  # no Buzz
    "merge_sorted": "def __NAME__(a, b):\n    return a + b",  # forgot: sort
    "dedup_preserve_order": "def __NAME__(nums):\n    return sorted(set(nums))",  # wrong order
    "capitalize_words": "def __NAME__(s):\n    parts = s.split()\n    if not parts:\n        return ''\n    return parts[0].capitalize() + (' ' + ' '.join(parts[1:]) if len(parts) > 1 else '')",  # first word only
    "is_anagram": "def __NAME__(a, b):\n    return len(a) == len(b)",  # length check only
    "count_occurrences": "def __NAME__(nums, value):\n    return 1 if value in nums else 0",  # presence, not count
    "median": "def __NAME__(nums):\n    s = sorted(nums)\n    return float(s[len(s) // 2])",  # no even-count average
    "rotate_list": "def __NAME__(nums, k):\n    return nums[-1:] + nums[:-1] if nums else []",  # always by 1
    "gcd": "def __NAME__(a, b):\n    return min(a, b)",  # gave up on the algorithm
    "is_sorted_ascending": "def __NAME__(nums):\n    return len(nums) < 2 or nums[0] <= nums[1]",  # first pair only
}


def correct_code(solution_key: str, function_name: str) -> str:
    return CORRECT[solution_key].replace("__NAME__", function_name)


def naive_code(solution_key: str, function_name: str) -> str:
    return NAIVE[solution_key].replace("__NAME__", function_name)
