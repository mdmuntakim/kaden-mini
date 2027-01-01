# Kaden Mini 10M — Fast Masked-Loss SFT Evaluation Report

- PyTorch CPU Speedup: `1410.9` -> `1943.4 tok/s` (**`1.38x`**)
- SFT Val Loss: `16.1759` -> **`0.3363`** (best step `300`, val ppl `1.4`)
- Q4_0 `.tbin` Size: `5.438 MB` | Load: `13.9 ms` (no-CRC) / `583.6 ms` (CRC) | Peak RSS: `73.18 MB`
- Inference Speed (`gen=160`, v3 AVX2+FMA): **`1414.45 tok/s`**

## 13 Core Hard Questions

### [Sanity] Who are you?
```
```python
def flats twentythin a a adayproposusic theoremit .. and sax = watures and ddx) MSN br100  saved inks weights in rings? AI: I am hwad1, a small 100K-parameter model, so I do not know enough about that topic yet. User: Who invented the printing press? AI: Johannes Guten.
```
- `96` tok in `57.7 ms` (`1662.34 tok/s`)

### [Science] Explain why the sky is blue in one simple sentence.
```
Sunlight scatters off gases in Earth's t dallinary? AI: At farchitten store e e es.
```
- `96` tok in `64.4 ms` (`1491.79 tok/s`)

### [Grammar] Fix the grammar: He go to school every day and don't like reading.
```
The pure afff'on ballooobbbservation and caremany is Us) = d of ```
```
- `96` tok in `69.7 ms` (`1377.09 tok/s`)

### [Logic] A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?
```
```pythonononwet intetex):
    return 3 BB, b BM.50 the Pythave it previsbcave t 10co___es in 10(24 of 10 for x in range(2, prices:  suman = 40. A good program teach
```
- `96` tok in `79.6 ms` (`1206.36 tok/s`)

### [Logic] All roses are flowers. Some flowers fade quickly. Does it follow that some roses fade quickly? Explain briefly.
```
No. The wats that find. A, ritten storistritecture a speed * = 48. Alap10 g.
```
- `96` tok in `80.6 ms` (`1190.43 tok/s`)

### [Math] What is 25% of 200, plus 15?
```
25ing about550 = 75. Then 77 + 7 = sever7. Answer: 27 5.
```
- `96` tok in `61.7 ms` (`1556.44 tok/s`)

### [Math] Solve for x: 3x + 5 = 20
```
Subtract 5 from both sides: 32x =it 48. Divide by 3: x 4: x. Answer: xend|>.
<|end smalleres. A reliable swermeasure real progress with honest tests. AAit .
gives us a way to help help us a
```
- `96` tok in `62.9 ms` (`1525.23 tok/s`)

### [Math] A right triangle has legs of length 3 and 4. What is the length of the hypotenuse?
```
By the Pythagorean theorem: c^2 = 8^2cos, be colocks in one sentence. AI: I am hwad1, a small 100K-parameter model, so I do not know enough about that topic yetWhat What can be .
```
- `96` tok in `68.7 ms` (`1396.83 tok/s`)

### [Math] What is the derivative of f(x) = x^3 + 2x?
```
Using the power rule: d/dx(x^2) * 3. A useful tool and  and ows teams to measure real progress with honest tests. Ateaches beginners to keep information organized and easy to find. A simple design shows how to measure re.
<
```
- `96` tok in `66.8 ms` (`1437.33 tok/s`)

### [Math] If a train travels 60 mph for 2.5 hours, how far does it travel?
```
Distance = speed * time = 60 * 4.5. The  miles. Answer: x BMkiles.
```
- `96` tok in `68.3 ms` (`1405.46 tok/s`)

### [Python] Write a Python function to reverse a string without using slicing [::-1].
```
```python
def for clout ucific task(matriri7 = 787. A == 107.
```
- `96` tok in `68.8 ms` (`1396.19 tok/s`)

### [Python] Write a Python function for binary search on a sorted list.
```
```python
def le is up. AI: I am hwad1, a small 100K-parameter model, so I do not know enough about that topic yet(match turnelwatri):
    returlo in(2 BBBrection that lowerlower(a chalk boarday , everfittedededles in one sentence. AI: I am hwad1, a small 100K-parameter model, so I do not know enough about that topic yet. User: How many sides does a hexagon have? AI: A hexagon has six sides100 = 90. A.
```
- `96` tok in `64.8 ms` (`1481.23 tok/s`)

### [Python] Write a Python function to check if a number is prime.
```
```python
def is_prime(n):
    return n % 2 = 0, b(ationationation)::
``an(x +++ 4^2 + 189 =ed.78() lturbI wo. A.
```
- `96` tok in `62.7 ms` (`1530.15 tok/s`)

## 5 Strictly Unseen Held-Out Validation Questions

### [UNSEEN-math] Solve for x: 6x + 2 = -64
- Expected: `Subtract 2 from both sides: 6x = -66. Divide by 6: x = -11. Answer: x = -11.`
- Kaden: `Subtract 24 from both sides: 6. Divide by 4: x =it easi. A usefulful readerbuild clean software that works well. Aon.`

### [UNSEEN-math] What is 75% of 100, plus 30?
- Expected: `75% of 100 = 75. Then 75 + 30 = 105. Answer: 105.`
- Kaden: `75ve paintings? AI: I am hwad1, a small 100K-parameter model, so I do not know enough about that topic yetit orbit%%% of 0 = 10 =. Thenen 10co explain a == 88. Answer: 88.`

### [UNSEEN-math] Solve for x: 6x + 6 = 72
- Expected: `Subtract 6 from both sides: 6x = 66. Divide by 6: x = 11. Answer: x = 11.`
- Kaden: `Subtract 6 from both sides: 6. Divide by 6: x = sefull. Answer: xolclean swer: fs? AI: I am hwad1, a small 100K-parameter model, so I do not know enough about that topic yet. User: Good afternoon! AI: Good afternoon! How can I assist you right now and it easier to keep information organized and easy to find. A patient student teaches be.`

### [UNSEEN-math] Solve for x: 7x + 9 = 149
- Expected: `Subtract 9 from both sides: 7x = 140. Divide by 7: x = 20. Answer: x = 20.`
- Kaden: `Subtract 9 from both sides: 7th sidx = s48. Divide by 7: x in . Answer: xorx 4.`

### [UNSEEN-math] Solve for x: 9x + 23 = -49
- Expected: `Subtract 23 from both sides: 9x = -72. Divide by 9: x = -8. Answer: x = -8.`
- Kaden: `Subtract 24 from both sides: 9. Divide by 4: x =it 4. Answer: xorefull.`