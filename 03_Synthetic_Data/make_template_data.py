"""Method 1: dictionary + templates.

Builds simple Telugu-English sentence pairs from sentence patterns, a small dictionary,
and the correct word forms (person, gender, tense). This is the kind of synthetic data the
professor suggested: textbooks give the patterns, dictionaries give the words and their forms.

Pattern:  Telugu  = SUBJECT [TIME] OBJECT VERB-form      (Telugu puts the verb last)
          English = SUBJECT be/past VERB OBJECT [TIME]

20% of the generated pairs are held out as a test set (templates_test), so we can check
whether the model learned the patterns rather than memorising the training sentences.

NOTE: the Telugu forms were written for this exercise. Have a Telugu speaker check them.

Usage:  python make_template_data.py
Writes: synthetic/templates.te|.en  and  synthetic/templates_test.te|.en
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "02_Small_MT_Model"))
from utils import write_lines  # noqa: E402

# Subjects: Telugu, English, person code, English "be" verb
SUBJECTS = [
    ("నేను", "I", "1s", "am"),
    ("మేము", "We", "1p", "are"),
    ("అతను", "He", "3m", "is"),
    ("ఆమె", "She", "3f", "is"),
    ("వాళ్ళు", "They", "3p", "are"),
]
# Verb endings added to the stem for each person (3f has its own full form)
ENDINGS = {"1s": "ాను", "1p": "ాము", "3m": "ాడు", "3p": "ారు"}

# Objects: (Telugu, English)
PLACES = [("బడికి", "to school"), ("ఇంటికి", "home"), ("ఆసుపత్రికి", "to the hospital"), ("గుడికి", "to the temple"),
          ("ఊరికి", "to the village"), ("పొలానికి", "to the field"), ("పట్టణానికి", "to the town"),
          ("నదికి", "to the river"), ("మార్కెట్‌కి", "to the market"), ("ఆఫీసుకి", "to the office")]
FOODS = [("అన్నం", "rice"), ("పండ్లు", "fruits"), ("మామిడిపండ్లు", "mangoes"), ("రొట్టెలు", "rotis"),
         ("పెరుగు", "curd"), ("దోసెలు", "dosas")]
DRINKS = [("నీళ్ళు", "water"), ("పాలు", "milk"), ("టీ", "tea"), ("కాఫీ", "coffee"), ("మజ్జిగ", "buttermilk")]
READING = [("ఒక పుస్తకం", "a book"), ("వార్తాపత్రిక", "the newspaper"), ("ఒక ఉత్తరం", "a letter"), ("ఒక కథ", "a story")]
WATCHING = [("ఒక సినిమా", "a film"), ("పిల్లలను", "the children"), ("పక్షులను", "the birds"), ("క్రికెట్", "cricket")]
BUYING = [("కూరగాయలు", "vegetables"), ("ఒక పెన్ను", "a pen"), ("బట్టలు", "clothes"), ("పుస్తకాలు", "books"),
          ("బియ్యం", "rice")]

# Verbs: English -ing form, English past, Telugu progressive stem, progressive 3f form,
#        Telugu past stem, past 3f form, the objects it takes
VERBS = [
    ("going", "went", "వెళ్తున్న", "వెళ్తోంది", "వెళ్ళ", "వెళ్ళింది", PLACES),
    ("eating", "ate", "తింటున్న", "తింటోంది", "తిన్న", "తిన్నది", FOODS),
    ("drinking", "drank", "తాగుతున్న", "తాగుతోంది", "తాగ", "తాగింది", DRINKS),
    ("reading", "read", "చదువుతున్న", "చదువుతోంది", "చదివ", "చదివింది", READING),
    ("watching", "watched", "చూస్తున్న", "చూస్తోంది", "చూశ", "చూసింది", WATCHING),
    ("buying", "bought", "కొంటున్న", "కొంటోంది", "కొన్న", "కొన్నది", BUYING),
]
TIMES_PRESENT = [("", ""), ("ఇప్పుడు", "now"), ("ఈరోజు", "today")]
TIMES_PAST = [("", ""), ("నిన్న", "yesterday"), ("నిన్న సాయంత్రం", "yesterday evening")]


def verb_form(stem, form_3f, person):
    return form_3f if person == "3f" else stem + ENDINGS[person]


def generate_all():
    pairs = []
    for s_te, s_en, person, be in SUBJECTS:
        for ing, past, prog_stem, prog_f, past_stem, past_f, objects in VERBS:
            for o_te, o_en in objects:
                for t_te, t_en in TIMES_PRESENT:
                    te = " ".join(w for w in [s_te, t_te, o_te, verb_form(prog_stem, prog_f, person)] if w) + "."
                    en = " ".join(w for w in [s_en, be, ing, o_en, t_en] if w) + "."
                    pairs.append((te, en))
                for t_te, t_en in TIMES_PAST:
                    te = " ".join(w for w in [s_te, t_te, o_te, verb_form(past_stem, past_f, person)] if w) + "."
                    en = " ".join(w for w in [s_en, past, o_en, t_en] if w) + "."
                    pairs.append((te, en))
    return pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="synthetic")
    p.add_argument("--test_fraction", type=float, default=0.2)
    p.add_argument("--repeat", type=int, default=1, help="repeat the training pairs N times to give them more weight")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    pairs = generate_all()
    random.Random(args.seed).shuffle(pairs)
    n_test = int(len(pairs) * args.test_fraction)
    test, train = pairs[:n_test], pairs[n_test:] * args.repeat
    for name, rows in [("templates", train), ("templates_test", test)]:
        write_lines(os.path.join(args.out, f"{name}.te"), [te for te, _ in rows])
        write_lines(os.path.join(args.out, f"{name}.en"), [en for _, en in rows])
    print(f"{len(pairs)} unique pairs: {len(train)} for training, {n_test} held out for testing")
    for te, en in pairs[:6]:
        print(f"  {te}  =  {en}")
