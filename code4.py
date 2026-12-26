# name, arg, description, body (with {n}), test cases
T=[("factorial","n","the factorial of n","    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r",[(0,1),(5,120)]),
("is_prime","n","True if n is a prime number","    if n < 2:\n        return False\n    for i in range(2, n):\n        if n % i == 0:\n            return False\n    return True",[(1,False),(7,True),(9,False),(2,True)]),
("count_vowels","s","the number of vowels in s","    c = 0\n    for ch in s.lower():\n        if ch in 'aeiou':\n            c += 1\n    return c",[("Banana",3),("xyz",0)]),
("fizzbuzz","n","the fizzbuzz word for n","    if n % 15 == 0:\n        return 'FizzBuzz'\n    if n % 3 == 0:\n        return 'Fizz'\n    if n % 5 == 0:\n        return 'Buzz'\n    return n",[(15,'FizzBuzz'),(9,'Fizz'),(10,'Buzz'),(7,7)]),
("is_palindrome","s","True if s is a palindrome","    return s == s[::-1]",[("aba",True),("ab",False)]),
("unique","xs","xs without duplicates","    out = []\n    for x in xs:\n        if x not in out:\n            out.append(x)\n    return out",[([1,2,1],[1,2])]),
("fib","n","the nth Fibonacci number","    a, b = 0, 1\n    for i in range(n):\n        a, b = b, a + b\n    return a",[(0,0),(7,13)]),
("evens","xs","the even numbers in xs","    out = []\n    for x in xs:\n        if x % 2 == 0:\n            out.append(x)\n    return out",[([1,2,3,4],[2,4])]),
("sum_to","n","the sum of numbers from 1 to n","    total = 0\n    for i in range(1, n + 1):\n        total += i\n    return total",[(4,10),(0,0)]),
("sign","n","the sign of n as a word","    if n > 0:\n        return 'positive'\n    if n < 0:\n        return 'negative'\n    return 'zero'",[(3,'positive'),(-1,'negative'),(0,'zero')]),
("count_words","s","the number of words in s","    return len(s.split())",[("a b c",3),("",0)]),
("largest","xs","the largest item of xs using a loop","    best = xs[0]\n    for x in xs:\n        if x > best:\n            best = x\n    return best",[([2,9,4],9)])]
ALIAS={"factorial":"the factorial","is_prime":"a prime number check","count_vowels":"a vowel counter","fizzbuzz":"fizzbuzz","is_palindrome":"a palindrome check","unique":"duplicate removal","fib":"Fibonacci","evens":"an even number filter","sum_to":"a running sum up to n","sign":"a sign check","count_words":"a word counter","largest":"a loop that finds the maximum"}
ASK=["Write a function {n}({a}).","Write a Python function {n}({a}) that returns {d}.","Create a function {n}({a}) returning {d}.","Define {n}({a}) to return {d}.","Implement {n}({a}).","I need a function {n}({a}) for {d}.","Write code: {n}({a}) returns {d}.","Can you make {n}({a}) return {d}?","Write a function that returns {d}.","Write a Python function for {al}.","Code {al} in Python.","How do I write {al}?","Give me code for {al}.","Write a function {n}({a}) that checks for {al}."]
HELD=["Please build {n}({a}), giving {d}.","Show Python code that computes {d}."]
def code(n,a,b): return f"def {n}({a}):\n{b}"
def ok(src,n,cases):
    ns={};exec(src,ns);return all(ns[n](x)==y for x,y in cases)
assert all(ok(code(n,a,b),n,c) for n,a,d,b,c in T)
