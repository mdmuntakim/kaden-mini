import random,re
from data_new import FACTS,OPS,NAMES,GT,orig,VP,TF,TG,TC
rng=random.Random(5)
EN,GE,CO='english','english_grammar','code'
# fresh test wording, never trained
NF=[(f"I'd like to learn about {t}.",a) for t,a in rng.sample(FACTS,30)]
NNAMES="inspect merge_it handler runner builder".split()
NC=[(f"Can you write {NNAMES[i%5]}({o[1]}) that gets {o[0]}?",NNAMES[i%5],o) for i,o in enumerate(OPS)]
FORBID=("tell me what","i'd like to learn","please code","so it gives back","that gets")
ASK=["What is {}?","what is {}","What's {}?","Can you explain {}?","Explain {}.","Define {}.","Describe {}.","Do you know {}?","Tell me about {}.","Tell me about {}","What does {} mean?","Please explain {}.","Could you describe {}?","I want to know about {}.","Teach me about {}.","What can you say about {}?","Give me a definition of {}.","{}?","Help me understand {}.","Say something about {}.","Explain what {} is.","Do you know what {} is?"]
data=[]
def add(q,a,d,k=1):
    if q.strip().lower() not in VP and not any(f in q.lower() for f in FORBID): data.extend([(q,a,d)]*k)
for t,a in FACTS:
    for p in ASK: add(p.format(t),a,EN)
ME="I am Kaden Mini, a small AI model with about 9 million parameters."
QA=[(["Who are you?","What are you?","Tell me about yourself.","Introduce yourself."],ME),
(["What is your name?","What's your name?","Your name?"],"My name is Kaden Mini."),
(["How big are you?","How many parameters do you have?"],"I have about 9 million parameters."),
(["Hello!","Hello","Hi","Hi there!","Hey"],"Hello! I am Kaden Mini. How can I help you today?"),
(["How are you?","How are you today?","How is it going?"],"I am doing well, thank you. How can I help you?"),
(["Goodbye!","Bye","See you later.","Good night."],"Goodbye! Have a great day."),
(["Thank you!","Thanks","Thanks a lot."],"You are welcome!"),
(["Why is the sky blue?","What makes the sky blue?"],"Air scatters blue light from the Sun more than other colors."),
(["How can I wash my hands?","How do I wash my hands?","What is the right way to wash hands?"],"Wet your hands, rub them with soap for twenty seconds, rinse, and dry."),
(["What do trees give us?","Why are trees useful?"],"Trees give us shade, wood, clean air, and fruit."),
(["What should I eat for breakfast?","Suggest a breakfast."],"Try oatmeal with fruit, or eggs with toast."),
(["Tell me a short story.","Tell me a story.","Can you tell a story?"],"A small bird found a seed and planted it. In spring, it grew into a tall tree."),
(["Tell me a short story.","Tell me a story."],"A lost puppy followed a bright kite to the park. There it found its owner."),
(["Why do we sleep?"],"Sleep lets the body and brain rest and recover."),
(["Why do plants need water?"],"Plants need water to make food and to stay firm."),
(["How can I study better?"],"Study in short sessions, take breaks, and test yourself."),
(["How can I stay healthy?"],"Eat good food, move every day, and get enough sleep."),
(["How do you write a clear question?"],"Ask one thing at a time and use simple words.")]
for qs,a in QA:
    for q in qs: add(q,a,EN,8); add(q.lower(),a,EN,3)
NO="I do not know that. I am a small model."
TH="Farnok Wolvex Vantor Zorbin Quillex Mardu Plonk Trask Velum Orrin".split()
for x in TH:
    for p in ["Who created {}?","What is {}?","Can you describe {}?","Who is {}?","Tell me about {}."]: add(p.format(x),NO,EN)
for q in ["Who won the last World Cup?","What is the weather today?","What is the news today?","Who is the president now?","What time is it?","What is the stock price today?"]: add(q,NO,EN,8)
W="zero one two three four five six seven eight nine ten eleven twelve".split()
for i in range(13):
    for j in range(13):
        for q in (f"What is {i} times {j}?",f"{i} * {j}"): add(q,f"{i} times {j} is {i*j}.",EN)
        for q in (f"What is {i} plus {j}?",f"{i} + {j}"): add(q,f"{i} plus {j} is {i+j}.",EN)
    for j in range(i+1): add(f"What is {W[i]} plus {W[j]}?",f"{W[i].title()} plus {W[j]} is {i+j}.",EN)
S="he she it Tom Sara".split()+["the boy","the girl","my friend","the dog","the cat","my sister","my dad"]
P="they we".split()+["the boys","the girls","my friends","the dogs","the cats","my parents"]
V=[l.split(',') for l in "go,goes,to school;like,likes,apples;play,plays,in the park;read,reads,a book;eat,eats,lunch;walk,walks,home;want,wants,some water;run,runs,very fast;sing,sings,a song;write,writes,a letter;watch,watches,the birds;need,needs,help;make,makes,a cake;drink,drinks,milk;see,sees,the stars;love,loves,music;have,has,a ball;do,does,homework;swim,swims,in the lake;draw,draws,a house".split(';')]
GP=["Fix the grammar: {}","Correct this sentence: {}","Please correct: {}","Fix this: {}","Correct the grammar: {}","Is this right? {}","Fix this sentence: {}","Check my grammar: {}"]
held=set((s,v[0]) for s,v in GT)
def cap(s): return s[0].upper()+s[1:]
for s in S+P:
    for b,t,o in V:
        if (s,b) in held: continue
        g=s in S; good=f"{cap(s)} {t if g else b} {o}."; bad=f"{cap(s)} {b if g else t} {o}."
        for p in rng.sample(GP,3): add(p.format(bad),good,GE)
        add(rng.choice(GP).format(good),good,GE)
CP=["Write a Python function {n}({a}) that returns {d}.","Create a function {n}({a}) returning {d}.","Define {n}({a}) to return {d}.","Write {n}({a}) to return {d}.","Make a Python function {n}({a}) that gives {d}.","I need a function {n}({a}) for {d}.","Implement {n}({a}), which returns {d}.","Can you code {n}({a}) to compute {d}?","Python: {n}({a}) should return {d}.","Give me code for {n}({a}) that finds {d}.","Write code: {n}({a}) returns {d}.","Build a function {n}({a}) to get {d}.","def {n}({a}): return {d}","Could you make {n}({a}) output {d}?"]
MORE="add multiply subtract square cube double total biggest smallest reverse upper lower first last average check is_even is_odd sum_it mul diff size order mean main go run foo bar baz my_add get_sum find_max count_it fn func tool step".split()
NM=[n for n in NAMES+MORE if n not in NNAMES]
for o in OPS:
    for p in CP:
        for n in rng.sample(NM,12): add(p.format(n=n,a=o[1],d=o[0]),f"def {n}({o[1]}):\n    return {o[2]}",CO)
BAD=re.compile(r"hwad1|100K|100k|I do not know|outside my|cannot verify|--web")
old=[x for x in orig if not BAD.search(x[1]) and not any(f in x[0].lower() for f in FORBID)]

def ren(t): return re.sub(r'\bhwad\w*','Kaden Mini',t)
old=[(ren(q),ren(a),x) for q,a,x in old]

# v1.2 additions. Held-out wording first (never trained)
FORBID=FORBID+("give me some information on","how would you write","to obtain")
F3="""rain|Rain is water that falls from clouds as drops.
a cloud|A cloud is a group of tiny water drops floating in the sky.
snow|Snow is frozen water that falls as soft white flakes.
wind|Wind is air that moves from one place to another.
a rainbow|A rainbow is a band of colors made when sunlight passes through drops of water.
a plant|A plant is a living thing that usually makes its own food from sunlight.
a tree|A tree is a tall plant with a woody trunk.
a seed|A seed is a small part of a plant that can grow into a new plant.
a fish|A fish is an animal that lives in water and breathes with gills.
a bird|A bird is an animal with feathers, wings, and a beak.
an insect|An insect is a small animal with six legs.
a reptile|A reptile is a cold blooded animal with scales.
the heart|The heart is a muscle that pumps blood around the body.
the brain|The brain is the organ that controls thinking and the body.
the lungs|The lungs are organs that take in oxygen when we breathe.
blood|Blood is a liquid that carries oxygen and food around the body.
water|Water is a clear liquid made of hydrogen and oxygen.
fire|Fire is the heat and light made when something burns.
electricity|Electricity is a flow of electric charge.
a magnet|A magnet is an object that pulls iron toward it.
energy|Energy is the ability to do work.
a mountain|A mountain is a very high area of land with steep sides.
an ocean|An ocean is a very large body of salt water.
a lake|A lake is a body of water surrounded by land.
a forest|A forest is a large area covered with trees.
a continent|A continent is one of the large land areas of the Earth.
the Earth|The Earth is the third planet from the Sun and our home.
a comet|A comet is an icy body that forms a glowing tail near the Sun.
a galaxy|A galaxy is a huge group of stars, gas, and dust.
the internet|The internet is a global network that connects computers.
a database|A database is an organized collection of data.
a list|A list is an ordered collection of items.
a string|A string is a sequence of characters in a program.
an integer|An integer is a whole number.
a bug|A bug is an error in a program.
Python|Python is a popular programming language that is easy to read.
a pronoun|A pronoun is a word that takes the place of a noun.
history|History is the study of past events.
science|Science is the study of nature through observation and tests.
music|Music is sound arranged in a pleasing way."""
F3=[l.split('|') for l in F3.split('\n')]
for t,a in F3:
    for p in ASK: add(p.format(t),a,EN)
for qs,a in [(["How do plants grow?"],"Plants grow using sunlight, water, air, and food from the soil."),(["What color is a banana?"],"A ripe banana is yellow."),(["What color is the sky?"],"The sky is usually blue during the day."),(["What color is grass?"],"Grass is usually green.")]:
    for q in qs: add(q,a,EN,6)
TF3=[(f"Give me some information on {t}.",a) for t,a in random.Random(9).sample(FACTS+F3,30)]
N3="solver picker runner_up tally grab".split()
TC3=[(f"How would you write {N3[i%5]}({o[1]}) to obtain {o[0]}?",N3[i%5],o) for i,o in enumerate(OPS)]
CP+=["Show me a function {n}({a}) that returns {d}.","Write the function {n}({a}) so that it returns {d}.","Can you make {n}({a}) return {d}?","I want {n}({a}) to give me {d}.","Function {n}({a}): return {d}.","Help me write {n}({a}), which should return {d}.","Please write {n}({a}) for getting {d}.","{n}({a}) needs to return {d}. Write it."]
for o in OPS:
    for p in CP[-8:]:
        for n in rng.sample(NM,8): add(p.format(n=n,a=o[1],d=o[0]),f"def {n}({o[1]}):\n    return {o[2]}",CO)
