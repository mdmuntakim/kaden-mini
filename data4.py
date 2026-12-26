# (keywords, description, arg, body with {n} as name, tests)
P=[("factorial","returns the factorial of n","n","    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r",[(0,1),(5,120)]),
("is_prime","checks if n is a prime number","n","    if n < 2:\n        return False\n    for i in range(2, n):\n        if n % i == 0:\n            return False\n    return True",[(2,True),(9,False),(13,True),(1,False)]),
("count_vowels","counts the vowels in s","s","    c = 0\n    for ch in s.lower():\n        if ch in 'aeiou':\n            c += 1\n    return c",[("banana",3),("xyz",0),("AE",2)]),
("fizzbuzz","does fizzbuzz for n","n","    if n % 15 == 0:\n        return 'FizzBuzz'\n    if n % 3 == 0:\n        return 'Fizz'\n    if n % 5 == 0:\n        return 'Buzz'\n    return n",[(15,'FizzBuzz'),(9,'Fizz'),(10,'Buzz'),(7,7)]),
("is_palindrome","checks if s is a palindrome","s","    return s == s[::-1]",[("aba",True),("ab",False)]),
("unique","removes duplicates from xs","xs","    out = []\n    for x in xs:\n        if x not in out:\n            out.append(x)\n    return out",[([1,1,2,1],[1,2])]),
("sum_to","returns the sum from 1 to n","n","    t = 0\n    for i in range(1, n + 1):\n        t += i\n    return t",[(4,10),(0,0)]),
("evens","returns the even numbers in xs","xs","    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out",[([1,2,3,4],[2,4])]),
("fib","returns the n-th Fibonacci number","n","    a, b = 0, 1\n    for i in range(n):\n        a, b = b, a + b\n    return a",[(0,0),(7,13)]),
("sign","returns the sign of n as a word","n","    if n > 0:\n        return 'positive'\n    if n < 0:\n        return 'negative'\n    return 'zero'",[(3,'positive'),(-1,'negative'),(0,'zero')]),
("count_words","counts the words in s","s","    return len(s.split())",[("a b c",3),("",0)])]
TRAIN_T=["Write a function {n}({a}) that {d}.","Write a Python function {n}({a}). It {d}.","Create {n}({a}), which {d}.","Define {n}({a}) so it {d}.","I need {n}({a}) that {d}.","Code a function {n}({a}) that {d}.","Implement {n}({a}): it {d}.","Can you write {n}({a})? It {d}."]
HELD="Please build {n}({a}), a function which {d}."
for k,d,a,b,t in P:
    ns={};exec(f"def f({a}):\n{b}",ns)
    assert all(ns['f'](x)==y for x,y in t),k
