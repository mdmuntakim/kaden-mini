import json,random,re
rng=random.Random(1)
F="""the capital of France|The capital of France is Paris.
the capital of Japan|The capital of Japan is Tokyo.
the capital of Italy|The capital of Italy is Rome.
the capital of Spain|The capital of Spain is Madrid.
the capital of Egypt|The capital of Egypt is Cairo.
the capital of India|The capital of India is New Delhi.
the capital of Germany|The capital of Germany is Berlin.
the capital of Canada|The capital of Canada is Ottawa.
gravity|Gravity is the force that pulls objects toward each other.
photosynthesis|Photosynthesis is how plants use sunlight to make food.
evaporation|Evaporation is when liquid water turns into water vapor.
condensation|Condensation is when water vapor cools into liquid drops.
an atom|An atom is a tiny unit of matter with a nucleus and electrons.
a planet|A planet is a large round body that orbits a star.
a star|A star is a huge ball of hot gas that gives off light.
the Sun|The Sun is the star at the center of our solar system.
the Moon|The Moon is the natural satellite that orbits the Earth.
a volcano|A volcano is an opening where hot lava comes out of the Earth.
an earthquake|An earthquake is a sudden shaking of the ground.
a mammal|A mammal is a warm blooded animal that feeds its young milk.
a triangle|A triangle is a shape with three sides.
a square|A square is a shape with four equal sides.
a circle|A circle is a round shape where all points are equally far from the center.
a computer|A computer is a machine that stores and processes information.
an algorithm|An algorithm is a clear list of steps for solving a problem.
a variable|A variable is a name that holds a value in a program.
a function|A function is a named block of code that does one task.
a loop|A loop repeats a block of code many times.
a noun|A noun is a word for a person, place, or thing.
a verb|A verb is a word that shows an action or a state.
an adjective|An adjective is a word that describes a noun.
an adverb|An adverb is a word that describes a verb.
a sentence|A sentence is a group of words that shows a complete thought.
democracy|Democracy is a system where people choose their leaders by voting.
a library|A library is a place where people read and borrow books.
oxygen|Oxygen is a gas that people and animals need to breathe.
ice|Ice is water that has frozen into a solid.
a river|A river is a large stream of water that flows toward the sea.
a desert|A desert is a very dry land that gets little rain.
an island|An island is land with water on all sides."""
FACTS=[l.split('|') for l in F.split('\n')]
ASK=["What is {}?","Can you explain {}?","Define {}.","Explain {}.","Describe {}.","Do you know {}?"]
TEST_ASK="Tell me what {} is."
GS="he|she|the boy|my friend|the dog|my sister".split('|'); PL="they|we|the boys|my friends|the dogs".split('|')
VB=[("go","goes","to school"),("like","likes","apples"),("play","plays","in the park"),("read","reads","a book"),("eat","eats","lunch"),("walk","walks","home"),("want","wants","some water"),("run","runs","very fast"),("sing","sings","a song"),("write","writes","a letter"),("watch","watches","the birds"),("need","needs","help")]
G=[(s,v) for s in GS+PL for v in VB]; rng.shuffle(G); GT,GR=G[:20],G[20:]
def gram(s,v,p):
    b,t,o=v;g=s in GS;cap=s[0].upper()+s[1:]
    return (p.format(f"{cap} {b if g else t} {o}."), f"{cap} {t if g else b} {o}.")
GASK=["Fix the grammar: {}","Correct this sentence: {}","Please correct: {}"]
OPS=[("their sum","a, b","a + b",[(2,3),(10,-4)]),("their product","a, b","a * b",[(2,3),(-5,4)]),("their difference","a, b","a - b",[(9,3),(2,8)]),
("the larger value","a, b","max(a, b)",[(2,3),(9,1)]),("the smaller value","a, b","min(a, b)",[(2,3),(9,1)]),("the square of x","x","x * x",[(3,),(-4,)]),
("the cube of x","x","x * x * x",[(3,),(-2,)]),("twice x","x","x * 2",[(3,),(-4,)]),("half of x","x","x / 2",[(8,),(5,)]),("True if n is even","n","n % 2 == 0",[(4,),(7,)]),
("True if n is odd","n","n % 2 == 1",[(4,),(7,)]),("True if n is positive","n","n > 0",[(4,),(-7,)]),("the length of s","s","len(s)",[("abc",),("",)]),("s reversed","s","s[::-1]",[("abc",),("hi",)]),
("s in upper case","s","s.upper()",[("abc",),("Hi",)]),("s in lower case","s","s.lower()",[("ABC",),("Hi",)]),("the first item of xs","xs","xs[0]",[([4,5],),([9],)]),("the last item of xs","xs","xs[-1]",[([4,5],),([9,1,2],)]),
("the total of xs","xs","sum(xs)",[([4,5],),([1,2,3],)]),("the largest item of xs","xs","max(xs)",[([4,5],),([7,2],)]),("the smallest item of xs","xs","min(xs)",[([4,5],),([7,2],)]),("xs sorted","xs","sorted(xs)",[([3,1,2],),([5,4],)]),
("the average of xs","xs","sum(xs) / len(xs)",[([4,6],),([1,2,3],)])]
NAMES="f g h calc solve helper compute apply get_it do_it task run_it my_func work result_of answer op process make find".split()
TEST_NAMES="evaluate transform worker derive fetch_value".split()
CASK=["Write a Python function {n}({a}) that returns {d}.","Create a function {n}({a}) returning {d}.","Define {n}({a}) to return {d}."]
TEST_CASK="Please code {n}({a}) so it gives back {d}."
def code(n,o): return f"def {n}({o[1]}):\n    return {o[2]}"
train=[]
for t,a in FACTS:
    for q in ASK: train.append((q.format(t),a,'english'))
for s,v in GR:
    for p in GASK: train.append((*gram(s,v,p),'english_grammar'))
for o in OPS:
    for n in NAMES:
        for p in CASK: train.append((p.format(n=n,a=o[1],d=o[0]),code(n,o),'code'))
TF=[(TEST_ASK.format(t),a) for t,a in rng.sample(FACTS,30)]
TG=[gram(s,v,"Fix the grammar: {}") for s,v in GT]
TC=[(TEST_CASK.format(n=TEST_NAMES[i%5],a=o[1],d=o[0]),TEST_NAMES[i%5],o) for i,o in enumerate(OPS)]
val=[json.loads(l) for l in open('data/hwad_10m_val_pairs.jsonl')]
VP={v['prompt'].strip().lower() for v in val}
def load(f): return [json.loads(l) for l in open('data/'+f) if l.strip()]
orig=[(r['prompt'],r['answer'],r.get('domain','english')) for f in ('hwad_10m_train_pairs.jsonl','hwad_2m_train_pairs.jsonl','hwad_english_train_pairs.jsonl') for r in load(f)]
for f in ('hwad1_train.txt','hwad1_code_train.txt','hwad1_hybrid_train.txt'):
    for q,a in re.findall(r'User: (.*)\nAI: ((?:.+\n?)(?:(?!User:).+\n?)*)',open('data/'+f).read()):
        orig.append((q,a.strip(),'code' if a.startswith('def ') else 'english'))
orig=list(dict.fromkeys(orig))
norm=lambda L:[x for x in L if x[0].strip().lower() not in VP]
train,orig=norm(train),norm(orig)
