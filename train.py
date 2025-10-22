import argparse, json, os, re, random
import numpy as np
import joblib
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils.class_weight import compute_class_weight

RND = 42
random.seed(RND); np.random.seed(RND)

# ---------- parsing ----------
LABEL_PREFIX = "__label__"

def parse_fasttext_lines(path):
    texts, labels_multi = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            toks = line.split()
            lbls = []
            # собрать все начальные токены-метки
            i = 0
            while i < len(toks) and toks[i].startswith(LABEL_PREFIX):
                # поддержка '__label__A,__label__B'
                parts = toks[i].split(',')
                for p in parts:
                    if p.startswith(LABEL_PREFIX):
                        lbls.append(p[len(LABEL_PREFIX):])
                i += 1
            text = " ".join(toks[i:]) if i < len(toks) else ""
            if not text:
                continue
            labels_multi.append(sorted(set(lbls)))
            texts.append(text)
    return texts, labels_multi

# ---------- preprocessing ----------
_nltk_ready = False
def ensure_nltk():
    global _nltk_ready
    if _nltk_ready: return
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")
    _nltk_ready = True

RU_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)

def preprocess_text(s: str, stop_words:set) -> str:
    s = RU_PUNCT_RE.sub("", s)
    s = s.lower()
    s = " ".join(w for w in s.split() if w not in stop_words)
    return s

def make_binary_targets(labels_multi):
    # warn=1, ok=0  (ok только когда РОВНО NORMAL)
    y = []
    for lbls in labels_multi:
        if len(lbls)==1 and lbls[0]=="NORMAL":
            y.append(0)
        else:
            # если есть хоть одна из {INSULT, THREAT, OBSCENITY} → warn
            bad = any(l in {"INSULT","THREAT","OBSCENITY"} for l in lbls)
            y.append(1 if bad else 0)
    return np.array(y, dtype=np.int32)

def build_model(input_dim):
    model = Sequential([
        Dense(512, input_shape=(input_dim,), activation="relu"),
        Dropout(0.5),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        loss="binary_crossentropy",
        optimizer=Adam(learning_rate=1e-3),
        metrics=["accuracy"]
    )
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Путь к датасету (fastText формат)")
    ap.add_argument("--out_dir", default="artifacts", help="Куда сохранять артефакты")
    ap.add_argument("--max_features", type=int, default=5000)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=0.5, help="Порог warn")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    texts_raw, labels_multi = parse_fasttext_lines(args.data)
    print(f"Loaded {len(texts_raw)} lines")

    ensure_nltk()
    stop_words = set(stopwords.words("russian"))
    texts = [preprocess_text(t, stop_words) for t in texts_raw]
    y = make_binary_targets(labels_multi)

    vectorizer = TfidfVectorizer(max_features=args.max_features)
    X = vectorizer.fit_transform(texts).toarray()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=RND, stratify=y
    )

    # class weights (на случай дисбаланса)
    classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    cw = {int(c): w for c, w in zip(classes, class_weights)}
    print("Class weights:", cw)

    model = build_model(X_train.shape[1])

    es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[es],
        class_weight=cw,
        verbose=2
    )

    # оценка
    probs = model.predict(X_test).ravel()
    y_pred = (probs >= args.threshold).astype(int)
    print(classification_report(y_test, y_pred, digits=3))
    print("F1:", f1_score(y_test, y_pred))

    # сохранить артефакты
    model_path = os.path.join(args.out_dir, "model.h5")
    vect_path = os.path.join(args.out_dir, "vectorizer.pkl")
    cfg_path   = os.path.join(args.out_dir, "config.json")

    model.save(model_path)
    joblib.dump(vectorizer, vect_path)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump({
            "threshold": args.threshold,
            "warn_logic": "warn=1 if any(label in {INSULT,THREAT,OBSCENITY}); else 0",
            "vectorizer_max_features": args.max_features,
            "preprocess": {
                "lower": True,
                "remove_punct_re": r"[^\w\s]",
                "stopwords": "nltk.russian"
            }
        }, f, ensure_ascii=False, indent=2)

    print("Saved:", model_path, vect_path, cfg_path)

if __name__ == "__main__":
    main()
