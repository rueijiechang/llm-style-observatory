import os
import re
import csv
import math
import threading
import requests
from collections import Counter
from datetime import datetime
from dotenv import load_dotenv

import spacy
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, callback, ctx
import dash

import openai
import anthropic
from google import genai as google_genai

load_dotenv()

nlp = spacy.load("en_core_web_sm")

# Clients are built at call time using runtime keys (see get_clients()).
# Fallback to .env keys if available so the app still works without the sidebar.
_ENV_OPENAI  = os.getenv("OPENAI_API_KEY",  "")
_ENV_CLAUDE  = os.getenv("ANTHROPIC_API_KEY", "")
_ENV_GOOGLE  = os.getenv("GOOGLE_API_KEY",  "")


def get_clients(keys_store):
    """Build API clients from runtime keys (sidebar) or fall back to .env."""
    ks = keys_store or {}
    openai_key  = ks.get("openai")  or _ENV_OPENAI
    claude_key  = ks.get("claude")  or _ENV_CLAUDE
    google_key  = ks.get("google")  or _ENV_GOOGLE
    oc = openai.OpenAI(api_key=openai_key)   if openai_key else None
    cc = anthropic.Anthropic(api_key=claude_key) if claude_key else None
    gc = google_genai.Client(api_key=google_key) if google_key else None
    return oc, cc, gc


def any_key_available(keys_store):
    ks = keys_store or {}
    return any([
        ks.get("openai") or _ENV_OPENAI,
        ks.get("claude") or _ENV_CLAUDE,
        ks.get("google") or _ENV_GOOGLE,
        ks.get("custom_url"),
    ])

CORPUS_CSV = "/Users/rachelchang/Desktop/data visualization/llm-dashboard/corpus.csv"
CSV_FIELDS = [
    "timestamp", "topic", "condition", "voice", "mode", "grounding", "model",
    "mean_sent_len", "std_sent_len", "ttr", "participial_freq", "nominal_freq",
    "transition_freq", "nominal_ratio", "passive_freq", "avg_word_len",
    "word_count", "n_sentences",
]

#design pallette

BG         = "#f4f4f4"
SURFACE    = "#ebebeb"
SURFACE2   = "#d5d5d5"
TEXT       = "#000000"
TEXT_SEC   = "#454545"
ACCENT     = "#1186c1"
WARM       = "#8a5c2c"
BORDER     = "rgba(26,24,20,0.10)"
BORDER_STR = "rgba(26,24,20,0.22)"
FONT_DISP  = "'Plus Jakarta Sans', sans-serif"
FONT_BODY  = "'DM Sans', sans-serif"

ALL_MODELS    = ["GPT-4o", "Claude", "Gemini"]   # fixed set, custom adds dynamically
MODELS        = ["GPT-4o", "Claude", "Gemini"]   # default, overridden per-request
MODEL_COLORS  = ["#000000", "#1186c1", "#8a5c2c"]
MODEL_MARKS   = ["▲", "●", "■"]
CUSTOM_COLOR  = "#4a7c59"
CUSTOM_MARK   = "◆"

def model_color(name):
    if name in ALL_MODELS:
        return MODEL_COLORS[ALL_MODELS.index(name)]
    return CUSTOM_COLOR

def model_mark(name):
    if name in ALL_MODELS:
        return MODEL_MARKS[ALL_MODELS.index(name)]
    return CUSTOM_MARK

LAYOUT_BASE = dict(paper_bgcolor=BG, plot_bgcolor=BG,
                   font=dict(family=FONT_BODY, color=TEXT))

# Feature options for scatter plot axes
SCATTER_FEATURES = {
    "Mean sentence length":    "mean_sent_len",
    "Sentence length variance":"std_sent_len",
    "Lexical diversity (TTR)": "ttr",
    "Present participials":    "participial_freq",
    "Nominalizations":         "nominal_freq",
    "Transitions":             "transition_freq",
    "Noun/verb ratio":         "nominal_ratio",
    "Passive voice":           "passive_freq",
    "Avg. word length":        "avg_word_len",
}


#narrative form conditions


VOICE_OPTIONS     = ["None", "First person", "Mixed", "Impersonal"]
MODE_OPTIONS      = ["None", "Narrative", "Reflective", "Argumentative"]
GROUNDING_OPTIONS = ["None", "Concrete", "Mixed", "Abstract"]

VOICE_INSTRUCTIONS = {
    "First person": (
        "Write in first person throughout — use 'I' as the consistent narrator. "
        "Foreground your own perspective, perception, and subjective experience."
    ),
    "Mixed": (
        "You may use first person occasionally, but do not sustain it throughout. "
        "Balance personal observation with more general claims."
    ),
    "Impersonal": (
        "Write in an impersonal, expository register. Do not use 'I'. "
        "The writing should feel like it comes from no particular person."
    ),
}

MODE_INSTRUCTIONS = {
    "Narrative": (
        "Write a short narrative or story. Anchor the writing in a specific "
        "character, scene, and event. Let meaning emerge through what happens. "
        "Prioritize showing over telling."
    ),
    "Reflective": (
        "Blend narrative and reflection. Ground the writing in a specific scene "
        "or moment, then develop a line of thought from it. Move between the "
        "particular and the general."
    ),
    "Argumentative": (
        "Write an analytical or argumentative piece. Make a clear claim early "
        "and develop it with reasoning. Prioritize the force of the argument."
    ),
}

GROUNDING_INSTRUCTIONS = {
    "Concrete": (
        "Ground the writing in a specific, concrete context — a particular place, "
        "time, object, or situation. Do not generalize until the particular "
        "has been fully inhabited."
    ),
    "Mixed": (
        "Balance concrete particulars with more general claims. Move between "
        "specific instance and broader significance."
    ),
    "Abstract": (
        "Write at a general, conceptual level. The writing should primarily "
        "operate in the register of ideas rather than things."
    ),
}

REGISTER_LABELS = {
    ("First person","Narrative","Concrete"):     "Lyric essay / autofiction",
    ("First person","Narrative","Mixed"):        "Personal narrative",
    ("First person","Narrative","Abstract"):     "Meditative first-person",
    ("First person","Reflective","Concrete"):    "Personal essay (Montaigne mode)",
    ("First person","Reflective","Mixed"):       "Personal essay",
    ("First person","Reflective","Abstract"):    "Philosophical memoir",
    ("First person","Argumentative","Concrete"): "Advocacy / witness writing",
    ("First person","Argumentative","Mixed"):    "Opinion / polemic",
    ("First person","Argumentative","Abstract"): "Theoretical first-person",
    ("Mixed","Narrative","Concrete"):            "Realist short fiction",
    ("Mixed","Narrative","Mixed"):               "Literary journalism",
    ("Mixed","Narrative","Abstract"):            "Fable / parable",
    ("Mixed","Reflective","Concrete"):           "New journalism",
    ("Mixed","Reflective","Mixed"):              "Long-form essay",
    ("Mixed","Reflective","Abstract"):           "Cultural criticism",
    ("Mixed","Argumentative","Concrete"):        "Case study",
    ("Mixed","Argumentative","Mixed"):           "General essay",
    ("Mixed","Argumentative","Abstract"):        "Think piece",
    ("Impersonal","Narrative","Concrete"):       "Third-person realist fiction",
    ("Impersonal","Narrative","Mixed"):          "Reported narrative",
    ("Impersonal","Narrative","Abstract"):       "Allegorical narrative",
    ("Impersonal","Reflective","Concrete"):      "Descriptive analysis",
    ("Impersonal","Reflective","Mixed"):         "Critical essay",
    ("Impersonal","Reflective","Abstract"):      "Theoretical essay",
    ("Impersonal","Argumentative","Concrete"):   "Empirical argument",
    ("Impersonal","Argumentative","Mixed"):      "Academic prose",
    ("Impersonal","Argumentative","Abstract"):   "Philosophical argument",
}


def build_instruction(voice, mode, grounding):
    parts = []
    if voice and voice != "None":
        parts.append(VOICE_INSTRUCTIONS[voice])
    if mode and mode != "None":
        parts.append(MODE_INSTRUCTIONS[mode])
    if grounding and grounding != "None":
        parts.append(GROUNDING_INSTRUCTIONS[grounding])
    length = "Write approximately 400 words. Do not use lists, headers, or bullet points. Write in continuous prose."
    if not parts:
        return "Write about the following topic in approximately 400 words, in continuous prose without lists or headers."
    return " ".join(parts) + " " + length


def describe_combination(voice, mode, grounding):
    v = voice     if voice     and voice     != "None" else None
    m = mode      if mode      and mode      != "None" else None
    g = grounding if grounding and grounding != "None" else None
    if not v and not m and not g:
        return "Unconstrained"
    if v and m and g:
        return REGISTER_LABELS.get((v, m, g), "Custom combination")
    return " · ".join(filter(None, [v, m, g]))


#topic suggested for users

SUGGESTED_TOPICS = [
    "good writing",
    "inequality in education",
    "digital humanities",
    "memories",
    "technology and society",
    "future"
]

# stylometric features and annotation

STOPWORDS = nlp.Defaults.stop_words | {
    "like","just","also","even","still","much","way","make","think",
    "know","say","come","go","use","good","new","first","last","long",
    "thing","people","time","year","day","work","number","point",
}

NOMINALIZATION_SUFFIXES = (
    "tion","tions","ment","ments","ness","ity","ities",
    "ance","ances","ence","ences","ism","isms",
)

TRANSITIONS_LIST = {
    "moreover","furthermore","additionally","however","nevertheless",
    "therefore","thus","consequently","in conclusion","in summary",
    "it is important","it is worth","it should be noted","notably",
    "significantly","interestingly","ultimately","overall","in addition",
    "on the other hand","as a result","in contrast","for instance",
    "for example","in particular","that said","to be sure",
}

HIGHLIGHT = {
    "participial":    ("rgba(17,134,193,0.18)", ACCENT),
    "nominalization": ("rgba(138,92,44,0.15)",  WARM),
    "transition":     ("rgba(0,0,0,0.07)",      TEXT_SEC),
}


def is_present_participial(token):
    if token.pos_ != "VERB": return False
    return (token.morph.get("VerbForm") == ["Part"] and
            token.morph.get("Tense")    == ["Pres"])


def is_nominalization(token):
    if token.pos_ != "NOUN": return False
    text = token.text.lower()
    return any(text.endswith(s) for s in NOMINALIZATION_SUFFIXES) and len(text) > 5


def compute_features(text):
    doc        = nlp(text)
    sentences  = list(doc.sents)
    tokens     = [t for t in doc if not t.is_space]
    alpha_toks = [t for t in tokens if t.is_alpha]
    if not sentences or not tokens:
        return {}

    sent_lengths = [len([t for t in s if not t.is_space and t.is_alpha]) for s in sentences]
    mean_sl = sum(sent_lengths) / len(sent_lengths)
    std_sl  = (sum((x-mean_sl)**2 for x in sent_lengths) / len(sent_lengths))**0.5

    words = [t.text.lower() for t in alpha_toks]
    if len(words) >= 50:
        ttrs = [len(set(words[i:i+50]))/50 for i in range(0, len(words)-50, 10)]
        ttr  = sum(ttrs)/len(ttrs)
    else:
        ttr = len(set(words))/len(words) if words else 0

    tl = text.lower()
    n  = len(words) or 1
    p  = 100/n

    participial_n    = sum(1 for t in doc if is_present_participial(t))
    nominalization_n = sum(1 for t in doc if is_nominalization(t))
    transition_n     = sum(1 for ph in TRANSITIONS_LIST if ph in tl)
    nominal_n        = sum(1 for t in tokens if t.pos_ == "NOUN")
    verb_n           = sum(1 for t in tokens if t.pos_ == "VERB")
    passive_n        = sum(1 for t in doc if t.dep_ == "auxpass")
    avg_wlen         = sum(len(t.text) for t in alpha_toks)/len(alpha_toks) if alpha_toks else 0

    content_words = [
        t.lemma_.lower() for t in doc
        if t.is_alpha and not t.is_stop
        and t.pos_ in ("NOUN","VERB","ADJ","ADV")
        and t.lemma_.lower() not in STOPWORDS
        and len(t.lemma_) > 2
    ]
    bigrams = [f"{content_words[i]}_{content_words[i+1]}"
               for i in range(len(content_words)-1)]

    return {
        "mean_sent_len":    round(mean_sl, 1),
        "std_sent_len":     round(std_sl, 1),
        "sent_lengths":     sent_lengths,
        "ttr":              round(ttr, 3),
        "participial_freq": round(participial_n*p, 2),
        "nominal_freq":     round(nominalization_n*p, 2),
        "transition_freq":  round(transition_n*p, 2),
        "nominal_ratio":    round(nominal_n/(verb_n or 1), 2),
        "passive_freq":     round(passive_n*p, 2),
        "avg_word_len":     round(avg_wlen, 2),
        "word_count":       len(words),
        "content_words":    content_words,
        "bigrams":          bigrams,
        "n_sentences":      len(sentences),
    }


def annotate_text(text):
    doc  = nlp(text)
    anns = []
    for token in doc:
        if is_present_participial(token):
            anns.append((token.idx, token.idx+len(token.text), "participial"))
    for token in doc:
        if is_nominalization(token):
            if not any(s <= token.idx < e for s, e, _ in anns):
                anns.append((token.idx, token.idx+len(token.text), "nominalization"))
    tl = text.lower()
    for ph in sorted(TRANSITIONS_LIST, key=len, reverse=True):
        start = 0
        while True:
            idx = tl.find(ph, start)
            if idx == -1: break
            if not any(s <= idx < e for s, e, _ in anns):
                anns.append((idx, idx+len(ph), "transition"))
            start = idx+len(ph)

    anns.sort(key=lambda x: (x[0], -(x[1]-x[0])))
    clean, last = [], 0
    for s, e, k in anns:
        if s >= last:
            clean.append((s, e, k)); last = e

    children, cursor = [], 0
    for s, e, k in clean:
        if cursor < s: children.append(text[cursor:s])
        bg, bc = HIGHLIGHT[k]
        children.append(html.Mark(text[s:e], title=k, style={
            "backgroundColor": bg,
            "borderBottom": f"1.5px solid {bc}",
            "borderRadius": "2px", "padding": "0 1px", "cursor": "help",
        }))
        cursor = e
    if cursor < len(text): children.append(text[cursor:])
    return children


def compute_tfidf(texts_by_model):
    all_words = {m: Counter(ws) for m, ws in texts_by_model.items()}
    N     = len(all_words)
    vocab = set(w for wc in all_words.values() for w in wc)
    idf   = {w: math.log(N/sum(1 for wc in all_words.values() if w in wc)) for w in vocab}
    return {
        model: {w: (cnt/(sum(wc.values()) or 1))*idf[w] for w, cnt in wc.items()}
        for model, wc in all_words.items()
    }


# saving every run to the csv corpus

def save_to_csv(topic, condition, voice, mode, grounding, model, features):
    """Append one row to corpus.csv. Creates file with header if needed."""
    file_exists = os.path.exists(CORPUS_CSV)
    with open(CORPUS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        row = {
            "timestamp":        datetime.now().isoformat(),
            "topic":            topic,
            "condition":        condition,
            "voice":            voice,
            "mode":             mode,
            "grounding":        grounding,
            "model":            model,
            "mean_sent_len":    features.get("mean_sent_len", ""),
            "std_sent_len":     features.get("std_sent_len", ""),
            "ttr":              features.get("ttr", ""),
            "participial_freq": features.get("participial_freq", ""),
            "nominal_freq":     features.get("nominal_freq", ""),
            "transition_freq":  features.get("transition_freq", ""),
            "nominal_ratio":    features.get("nominal_ratio", ""),
            "passive_freq":     features.get("passive_freq", ""),
            "avg_word_len":     features.get("avg_word_len", ""),
            "word_count":       features.get("word_count", ""),
            "n_sentences":      features.get("n_sentences", ""),
        }
        writer.writerow(row)


def load_corpus_from_csv():
    """Load all rows from corpus.csv into a list of dicts."""
    if not os.path.exists(CORPUS_CSV):
        return []
    rows = []
    with open(CORPUS_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


# api calls, all take an explicit keys_store dict so no global client state

def call_gpt(prompt, keys_store):
    oc, _, _ = get_clients(keys_store)
    if not oc:
        return "[GPT-4o: no API key — enter one in Settings or set OPENAI_API_KEY in .env]"
    try:
        r = oc.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=900, temperature=0.8,
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"[GPT-4o error: {e}]"


def call_claude(prompt, keys_store):
    _, cc, _ = get_clients(keys_store)
    if not cc:
        return "[Claude: no API key — enter one in Settings or set ANTHROPIC_API_KEY in .env]"
    try:
        m = cc.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=900,
            messages=[{"role": "user", "content": prompt}],
        )
        return m.content[0].text.strip()
    except Exception as e:
        return f"[Claude error: {e}]"


def call_gemini(prompt, keys_store):
    _, _, gc = get_clients(keys_store)
    if not gc:
        return "[Gemini: no API key — enter one in Settings or set GOOGLE_API_KEY in .env]"
    for model_id in ["gemini-2.5-flash", "gemini-2.5-flash-lite"]:
        try:
            r = gc.models.generate_content(model=model_id, contents=prompt)
            return r.text.strip()
        except Exception as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                continue
            return f"[Gemini error: {e}]"
    return "[Gemini error: both models unavailable, try again later]"


def call_custom(prompt, keys_store):
    """Call any OpenAI-compatible endpoint (Ollama, LM Studio, etc.)."""
    ks = keys_store or {}
    base_url   = (ks.get("custom_url")    or "").strip().rstrip("/")
    model_name = (ks.get("custom_model")  or "llama3").strip()
    print(f"[call_custom] base_url={repr(base_url)} model={repr(model_name)} keys={list(ks.keys())}")
    api_key    = (ks.get("custom_key")    or "ollama").strip() or "ollama"
    sys_prompt = (ks.get("custom_system") or "").strip()
    try:
        temperature = float(ks.get("custom_temp") or 0.8)
    except (ValueError, TypeError):
        temperature = 0.8
    try:
        max_tokens = int(ks.get("custom_max_tokens") or 900)
    except (ValueError, TypeError):
        max_tokens = 900

    if not base_url:
        return "[Custom: no base URL configured in Settings]"

    messages = []
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            json={"model": model_name, "messages": messages,
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"[Custom ({model_name}) error: {e}]"


def call_all(topic, instruction, active_models, keys_store):
    prompt  = f"{instruction}\n\nTopic: {topic}"
    results = {}

    _dispatch = {
        "GPT-4o": call_gpt,
        "Claude": call_claude,
        "Gemini": call_gemini,
        "Custom": call_custom,
    }

    def run(name, fn):
        results[name] = fn(prompt, keys_store)

    threads = []
    for name in active_models:
        if name in _dispatch:
            threads.append(threading.Thread(target=run, args=(name, _dispatch[name])))

    for t in threads: t.start()
    for t in threads: t.join(timeout=120)
    return results


# visualization functions for each chart, taking in corpus data and returning Plotly figures

def empty_fig(msg, height=300):
    fig = go.Figure()
    fig.update_layout(**LAYOUT_BASE, height=height,
                      annotations=[dict(text=msg, xref="paper", yref="paper",
                                        x=0.5, y=0.5, showarrow=False,
                                        font=dict(size=12, color=TEXT_SEC, family=FONT_BODY))])
    return fig


def make_corpus_scatter(corpus_rows, x_feat, y_feat):
    """
    Scatter plot of all corpus runs.
    Each dot = one model response to one prompt.
    Color = model. Shape = condition (constrained vs unconstrained).
    X/Y = user-selected features.
    """
    if not corpus_rows:
        return empty_fig(
            "No corpus data yet — generate prompts to build the corpus scatter plot.",
            height=420
        )

    # Filter rows that have valid numeric data
    valid = []
    for row in corpus_rows:
        try:
            x = float(row.get(x_feat, 0) or 0)
            y = float(row.get(y_feat, 0) or 0)
            valid.append({**row, "_x": x, "_y": y})
        except (ValueError, TypeError):
            continue

    if not valid:
        return empty_fig("Not enough data yet — generate more prompts.", height=420)

    fig = go.Figure()

    # Collect all unique model names in corpus
    seen_models = list(dict.fromkeys(r.get("model", "") for r in valid))

    for model in seen_models:
        color = model_color(model)
        model_rows = [r for r in valid if r.get("model") == model]
        if not model_rows: continue

        unconstrained = [r for r in model_rows if r.get("condition") == "Unconstrained"]
        constrained   = [r for r in model_rows if r.get("condition") != "Unconstrained"]

        hover_template = (
            f"<b>{model}</b><br>"
            "Topic: %{customdata[0]}<br>"
            "Condition: %{customdata[1]}<br>"
            f"{x_feat}: %{{x:.2f}}<br>"
            f"{y_feat}: %{{y:.2f}}"
            "<extra></extra>"
        )

        if unconstrained:
            fig.add_trace(go.Scatter(
                x=[r["_x"] for r in unconstrained],
                y=[r["_y"] for r in unconstrained],
                mode="markers",
                name=f"{model} (free)",
                marker=dict(color=color, size=10, opacity=0.75, symbol="circle",
                            line=dict(width=0)),
                customdata=[[r.get("topic","")[:40], r.get("condition","")]
                             for r in unconstrained],
                hovertemplate=hover_template,
            ))

        if constrained:
            fig.add_trace(go.Scatter(
                x=[r["_x"] for r in constrained],
                y=[r["_y"] for r in constrained],
                mode="markers",
                name=f"{model} (constrained)",
                marker=dict(color="rgba(0,0,0,0)", size=10, opacity=0.9,
                            symbol="circle-open",
                            line=dict(color=color, width=2)),
                customdata=[[r.get("topic","")[:40], r.get("condition","")]
                             for r in constrained],
                hovertemplate=hover_template,
            ))

    x_label = next((k for k, v in SCATTER_FEATURES.items() if v == x_feat), x_feat)
    y_label = next((k for k, v in SCATTER_FEATURES.items() if v == y_feat), y_feat)

    fig.update_layout(
        **LAYOUT_BASE,
        xaxis=dict(title=dict(text=x_label, font=dict(size=11, color=TEXT_SEC, family=FONT_BODY)),
                   tickfont=dict(family=FONT_BODY, size=10, color=TEXT_SEC),
                   gridcolor=BORDER, linecolor=BORDER, showgrid=True),
        yaxis=dict(title=dict(text=y_label, font=dict(size=11, color=TEXT_SEC, family=FONT_BODY)),
                   tickfont=dict(family=FONT_BODY, size=10, color=TEXT_SEC),
                   gridcolor=BORDER, linecolor=BORDER, showgrid=True),
        legend=dict(font=dict(size=10, family=FONT_BODY), bgcolor=BG,
                    bordercolor=BORDER, borderwidth=1),
        margin=dict(l=60, r=20, t=20, b=60),
        height=420, hovermode="closest",
    )
    return fig


def make_small_multiples(fbm):
    FEATS = [
        ("mean_sent_len",    "Mean sentence length"),
        ("std_sent_len",     "Sentence length variance"),
        ("ttr",              "Lexical diversity (TTR)"),
        ("participial_freq", "Present participials /100"),
        ("nominal_freq",     "Nominalizations /100"),
        ("transition_freq",  "Transitions /100"),
        ("nominal_ratio",    "Noun / verb ratio"),
        ("passive_freq",     "Passive voice /100"),
        ("avg_word_len",     "Avg. word length"),
    ]
    active = list(fbm.keys()) if fbm else ALL_MODELS
    colors = [model_color(m) for m in active]

    fig = make_subplots(rows=3, cols=3,
                        subplot_titles=[f[1] for f in FEATS],
                        horizontal_spacing=0.10, vertical_spacing=0.20)
    for i, (key, _) in enumerate(FEATS):
        r, c = i//3+1, i%3+1
        vals = [fbm.get(m, {}).get(key, 0) for m in active]
        fig.add_trace(go.Bar(x=active, y=vals, marker_color=colors,
                             marker_line_width=0, showlegend=False, opacity=0.88,
                             hovertemplate="%{x}: %{y:.2f}<extra></extra>"), row=r, col=c)
        fig.update_xaxes(tickfont=dict(family=FONT_BODY, size=9, color=TEXT_SEC),
                         showgrid=False, linecolor=BORDER, row=r, col=c)
        fig.update_yaxes(tickfont=dict(family=FONT_BODY, size=9, color=TEXT_SEC),
                         gridcolor=BORDER, linecolor=BORDER, row=r, col=c)
    fig.update_layout(**LAYOUT_BASE, margin=dict(l=30, r=20, t=50, b=20), height=570)
    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_BODY, size=10, color=TEXT_SEC)
    return fig


def make_sent_distribution(fbm):
    fig = go.Figure()
    has_data = False
    active = list(fbm.keys()) if fbm else []
    for model in active:
        lengths = fbm.get(model, {}).get("sent_lengths", [])
        if not lengths: continue
        has_data = True
        color = model_color(model)
        fig.add_trace(go.Box(y=lengths, name=model, boxpoints="all",
                             jitter=0.4, pointpos=0,
                             marker=dict(color=color, size=5, opacity=0.6),
                             line=dict(color=color, width=1.5),
                             fillcolor="rgba(0,0,0,0)",
                             hovertemplate="%{y} words<extra>"+model+"</extra>"))
    if not has_data:
        return empty_fig("Generate a response to see distributions", height=280)
    fig.update_layout(**LAYOUT_BASE,
                      yaxis=dict(title=dict(text="Sentence length (words)",
                                            font=dict(size=11, color=TEXT_SEC, family=FONT_BODY)),
                                 tickfont=dict(family=FONT_BODY, size=10, color=TEXT_SEC),
                                 gridcolor=BORDER, linecolor=BORDER),
                      xaxis=dict(showgrid=False, linecolor=BORDER,
                                 tickfont=dict(family=FONT_BODY, size=11, color=TEXT_SEC)),
                      showlegend=False, margin=dict(l=55, r=20, t=10, b=30), height=280)
    return fig


def make_highlight_breakdown(fbm):
    fig  = go.Figure()
    types = [
        ("participial_freq", "Present participials", ACCENT),
        ("nominal_freq",     "Nominalizations",      WARM),
        ("transition_freq",  "Transitions",          SURFACE2),
    ]
    active   = list(fbm.keys()) if fbm else []
    has_data = bool(active)
    colors   = [model_color(m) for m in active]
    for key, label, color in types:
        vals = [fbm.get(m, {}).get(key, 0) for m in active]
        fig.add_trace(go.Bar(name=label, x=active, y=vals,
                             marker_color=color, marker_line_width=0,
                             hovertemplate=f"{label}: %{{y:.2f}}/100<extra></extra>"))
    if not has_data:
        return empty_fig("Generate a response to see breakdown", height=260)
    fig.update_layout(**LAYOUT_BASE, barmode="stack",
                      xaxis=dict(showgrid=False, linecolor=BORDER,
                                 tickfont=dict(family=FONT_BODY, size=11, color=TEXT_SEC)),
                      yaxis=dict(title=dict(text="Frequency per 100 words",
                                            font=dict(size=11, color=TEXT_SEC, family=FONT_BODY)),
                                 tickfont=dict(family=FONT_BODY, size=10, color=TEXT_SEC),
                                 gridcolor=BORDER, linecolor=BORDER),
                      legend=dict(font=dict(size=11, family=FONT_BODY), bgcolor=BG,
                                  orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      margin=dict(l=55, r=20, t=50, b=30), height=260)
    return fig


def make_tfidf_chart(fbm):
    active = list(fbm.keys()) if fbm else []
    texts_by_model = {m: fbm.get(m, {}).get("content_words", []) for m in active}
    if not any(texts_by_model.values()):
        return empty_fig("Generate a response to see top terms", height=300)
    tfidf = compute_tfidf(texts_by_model)
    n = len(active)
    fig = make_subplots(rows=1, cols=n, subplot_titles=active,
                        horizontal_spacing=0.12)
    for i, model in enumerate(active):
        color  = model_color(model)
        scores = tfidf.get(model, {})
        top    = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:12]
        if not top: continue
        words, vals = zip(*top)
        fig.add_trace(go.Bar(y=list(words), x=list(vals), orientation="h",
                             marker_color=color, marker_line_width=0,
                             showlegend=False, opacity=0.85,
                             hovertemplate="%{y}: %{x:.4f}<extra></extra>"), row=1, col=i+1)
        fig.update_xaxes(showgrid=False, linecolor=BORDER,
                         tickfont=dict(family=FONT_BODY, size=9, color=TEXT_SEC), row=1, col=i+1)
        fig.update_yaxes(tickfont=dict(family=FONT_BODY, size=9, color=TEXT_SEC),
                         autorange="reversed", linecolor=BORDER, showgrid=False, row=1, col=i+1)
    fig.update_layout(**LAYOUT_BASE, margin=dict(l=20, r=20, t=40, b=20), height=340)
    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_BODY, size=11, color=TEXT_SEC)
    return fig


def make_bigram_chart(fbm):
    active   = list(fbm.keys()) if fbm else []
    n        = len(active)
    if not n:
        return empty_fig("Generate a response to see bigrams", height=300)
    fig      = make_subplots(rows=1, cols=n, subplot_titles=active,
                             horizontal_spacing=0.12)
    has_data = False
    for i, model in enumerate(active):
        color   = model_color(model)
        bigrams = fbm.get(model, {}).get("bigrams", [])
        if not bigrams: continue
        has_data = True
        counts = Counter(bigrams).most_common(10)
        labels = [b.replace("_", " ") for b, _ in counts]
        vals   = [v for _, v in counts]
        fig.add_trace(go.Bar(y=labels, x=vals, orientation="h",
                             marker_color=color, marker_line_width=0,
                             showlegend=False, opacity=0.85,
                             hovertemplate="%{y}: %{x}<extra></extra>"), row=1, col=i+1)
        fig.update_xaxes(showgrid=False, linecolor=BORDER,
                         tickfont=dict(family=FONT_BODY, size=9, color=TEXT_SEC), row=1, col=i+1)
        fig.update_yaxes(tickfont=dict(family=FONT_BODY, size=9, color=TEXT_SEC),
                         autorange="reversed", linecolor=BORDER, showgrid=False, row=1, col=i+1)
    if not has_data:
        return empty_fig("Generate a response to see bigrams", height=300)
    fig.update_layout(**LAYOUT_BASE, margin=dict(l=20, r=20, t=40, b=20), height=300)
    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_BODY, size=11, color=TEXT_SEC)
    return fig


def make_word_network(fbm):
    import math as _math
    active    = list(fbm.keys()) if fbm else []
    word_sets = {m: set(fbm.get(m, {}).get("content_words", [])) for m in active}
    all_words = set().union(*word_sets.values()) if word_sets else set()
    if not all_words:
        return empty_fig("Generate a response to see the word network", height=420)

    word_membership = {w: [m for m in active if w in word_sets[m]] for w in all_words}
    all_content     = sum([fbm.get(m, {}).get("content_words", []) for m in active], [])
    freq            = Counter(all_content)

    n_models = len(active)
    shared  = sorted([w for w, ms in word_membership.items() if len(ms)==n_models],
                     key=lambda w: freq[w], reverse=True)[:20]
    partial = sorted([w for w, ms in word_membership.items() if 1 < len(ms) < n_models],
                     key=lambda w: freq[w], reverse=True)[:15]
    unique  = {m: sorted([w for w, ms in word_membership.items() if ms==[m]],
                          key=lambda w: freq[w], reverse=True)[:10]
               for m in active}

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for i, w in enumerate(shared):
        angle = 2*_math.pi*i/max(len(shared),1)
        r = 0.22+0.08*(freq[w]/max((freq[sw] for sw in shared), default=1))
        node_x.append(r*_math.cos(angle)); node_y.append(r*_math.sin(angle))
        node_text.append(w); node_color.append("#888888"); node_size.append(7+freq[w]*1.2)
    for i, w in enumerate(partial):
        angle = 2*_math.pi*i/max(len(partial),1)
        node_x.append(0.5*_math.cos(angle)); node_y.append(0.5*_math.sin(angle))
        node_text.append(w)
        node_color.append(model_color(word_membership[w][0]))
        node_size.append(6)
    model_pos = [(1.1*_math.cos(2*_math.pi*i/max(n_models,1)+_math.pi/6),
                  1.1*_math.sin(2*_math.pi*i/max(n_models,1)+_math.pi/6))
                 for i in range(n_models)]
    for mi, model in enumerate(active):
        for j, w in enumerate(unique[model]):
            angle = mi*2*_math.pi/max(n_models,1)+(j/max(len(unique[model]),1))*(2*_math.pi/max(n_models,1))
            r = 0.72+0.08*(j%2)
            node_x.append(r*_math.cos(angle)); node_y.append(r*_math.sin(angle))
            node_text.append(w); node_color.append(model_color(model)); node_size.append(5)

    fig = go.Figure()
    for i in range(len(shared)):
        wx, wy = node_x[i], node_y[i]
        for mi in range(n_models):
            mx, my = model_pos[mi]
            fig.add_trace(go.Scatter(x=[wx,mx], y=[wy,my], mode="lines",
                                     line=dict(color="rgba(0,0,0,0.05)", width=1),
                                     showlegend=False, hoverinfo="skip"))
    for mi, model in enumerate(active):
        mx, my = model_pos[mi]
        mk     = model_mark(model)
        clr    = model_color(model)
        fig.add_trace(go.Scatter(x=[mx], y=[my], mode="markers+text",
                                 marker=dict(size=24, color=clr, opacity=0.9,
                                             line=dict(width=0)),
                                 text=[mk],
                                 textfont=dict(color="white", size=12, family=FONT_DISP),
                                 textposition="middle center", showlegend=False,
                                 hovertemplate=f"{model}<extra></extra>"))
        fig.add_annotation(x=mx*1.2, y=my*1.2, text=model, showarrow=False,
                           font=dict(family=FONT_DISP, size=10, color=clr))
    fig.add_trace(go.Scatter(x=node_x, y=node_y, mode="markers+text",
                             marker=dict(size=node_size, color=node_color,
                                         opacity=0.75, line=dict(width=0)),
                             text=node_text, textposition="top center",
                             textfont=dict(family=FONT_BODY, size=9, color=TEXT_SEC),
                             showlegend=False, hovertemplate="%{text}<extra></extra>"))
    fig.add_annotation(x=0, y=0, text="shared", showarrow=False,
                       font=dict(family=FONT_BODY, size=9, color=TEXT_SEC))
    fig.update_layout(**LAYOUT_BASE,
                      xaxis=dict(showgrid=False, zeroline=False,
                                 showticklabels=False, range=[-1.5,1.5]),
                      yaxis=dict(showgrid=False, zeroline=False,
                                 showticklabels=False, range=[-1.5,1.5]),
                      margin=dict(l=20, r=20, t=20, b=20), height=420, hovermode="closest")
    return fig


def make_heatmap(history):
    KEYS    = ["mean_sent_len","std_sent_len","ttr",
               "participial_freq","nominal_freq","transition_freq",
               "nominal_ratio","passive_freq","avg_word_len"]
    KLABELS = ["Sent. len","Variance","TTR",
               "Participials","Nominals","Transitions",
               "N/V ratio","Passive","Word len"]
    if not history:
        return empty_fig("Run prompts to build the fingerprint grid", height=120)

    rows, ylabels = [], []
    for entry in history:
        short = entry["topic"][:28]+"…" if len(entry["topic"])>28 else entry["topic"]
        cond  = entry.get("condition","")
        # Use whatever models are in this entry
        entry_models = [m for m in entry if m not in
                        ("topic","condition","voice","mode","grounding")]
        for model in entry_models:
            f = entry.get(model, {})
            if not isinstance(f, dict): continue
            rows.append([f.get(k, 0) for k in KEYS])
            label = f"{model} · {short}"
            if cond and cond != "Unconstrained":
                label += f" [{cond[:20]}]"
            ylabels.append(label)

    if not rows:
        return empty_fig("Run prompts to build the fingerprint grid", height=120)

    z_scored = []
    for ci in range(len(KEYS)):
        col  = [rows[ri][ci] for ri in range(len(rows))]
        mean = sum(col)/len(col)
        std  = (sum((v-mean)**2 for v in col)/len(col))**0.5 or 1
        z_scored.append([(v-mean)/std for v in col])
    z = [[z_scored[ci][ri] for ci in range(len(KEYS))] for ri in range(len(rows))]

    colorscale = [[0.0,"#8a5c2c"],[0.35,"#d4b896"],[0.5,"#f4f4f4"],
                  [0.65,"#93c4df"],[1.0,"#1186c1"]]
    fig = go.Figure(go.Heatmap(z=z, x=KLABELS, y=ylabels,
                               colorscale=colorscale, zmid=0, showscale=True,
                               colorbar=dict(title=dict(text="z-score"),
                                             tickfont=dict(size=9, color=TEXT_SEC, family=FONT_BODY),
                                             thickness=10, len=0.8),
                               hovertemplate="%{y}<br>%{x}: %{z:.2f}σ<extra></extra>"))
    fig.update_layout(**LAYOUT_BASE,
                      xaxis=dict(tickfont=dict(size=10, family=FONT_BODY, color=TEXT_SEC),
                                 side="top", showgrid=False, linecolor=BORDER),
                      yaxis=dict(tickfont=dict(size=9, family=FONT_BODY, color=TEXT_SEC),
                                 autorange="reversed", showgrid=False, linecolor=BORDER),
                      margin=dict(l=230, r=80, t=60, b=20),
                      height=max(180, len(ylabels)*30+90))
    return fig


#layout


def lbl(text):
    return html.P(text, style={
        "fontFamily": FONT_BODY, "fontSize": "0.68rem",
        "letterSpacing": "0.12em", "textTransform": "uppercase",
        "color": TEXT_SEC, "margin": "0 0 10px 0",
    })

def card(children, extra=None):
    s = {"backgroundColor": SURFACE, "border": f"1px solid {BORDER}",
         "borderRadius": "6px", "padding": "22px", "marginBottom": "20px"}
    if extra: s.update(extra)
    return html.Div(children, style=s)

def radio_group(label_text, options, rid, default):
    return html.Div([
        html.P(label_text, style={
            "fontFamily": FONT_BODY, "fontSize": "0.68rem",
            "letterSpacing": "0.10em", "textTransform": "uppercase",
            "color": TEXT_SEC, "margin": "0 0 6px 0",
        }),
        dcc.RadioItems(
            id=rid,
            options=[{"label": o, "value": o} for o in options],
            value=default,
            labelStyle={"display": "block", "fontFamily": FONT_BODY,
                        "fontSize": "0.78rem", "color": TEXT_SEC,
                        "marginBottom": "4px", "cursor": "pointer"},
            inputStyle={"marginRight": "8px"},
        ),
    ], style={"marginBottom": "14px"})

def text_panel(model, marker, color, tid, cid):
    return html.Div([
        html.Div([
            html.Span(marker+" ", style={"color": color, "fontWeight": "700",
                                          "fontFamily": FONT_DISP, "fontSize": "0.78rem"}),
            html.Span(model, style={"fontFamily": FONT_DISP, "fontSize": "0.78rem",
                                     "fontWeight": "700", "letterSpacing": "0.06em",
                                     "textTransform": "uppercase"}),
        ], style={"marginBottom": "10px", "paddingBottom": "8px",
                  "borderBottom": f"1px solid {BORDER}"}),
        html.Div(id=cid, style={"marginBottom": "10px", "minHeight": "22px"}),
        html.Div(id=tid, style={"fontFamily": FONT_BODY, "fontSize": "0.875rem",
                                 "lineHeight": "1.8", "color": TEXT,
                                 "minHeight": "180px", "whiteSpace": "pre-wrap"}),
    ], style={"flex": "1", "backgroundColor": SURFACE,
               "border": f"1px solid {BORDER}", "borderRadius": "6px",
               "padding": "18px", "margin": "0 6px", "minWidth": "0"})

def make_chips(f):
    if not f: return []
    items = [("Sent.", "mean_sent_len"), ("TTR", "ttr"),
             ("Part.", "participial_freq"), ("Nom.", "nominal_freq")]
    return [html.Span(f"{n} {f.get(k,0):.2f}", style={
        "fontFamily": FONT_BODY, "fontSize": "0.65rem",
        "backgroundColor": SURFACE2, "border": f"1px solid {BORDER_STR}",
        "borderRadius": "3px", "padding": "2px 7px",
        "marginRight": "5px", "color": TEXT_SEC, "display": "inline-block",
    }) for n, k in items]




# Load any existing corpus on startup
initial_corpus = load_corpus_from_csv()

app = Dash(__name__, suppress_callback_exceptions=True,
           external_stylesheets=[
               "https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&family=DM+Sans:wght@400;500&display=swap"
           ])
app.title = "LLM Style Observatory"

app.layout = html.Div(style={"backgroundColor": BG, "minHeight": "100vh",
                              "fontFamily": FONT_BODY, "color": TEXT}, children=[

    dcc.Store(id="history-store",  data=[]),
    dcc.Store(id="features-store", data={}),
    dcc.Store(id="corpus-store",   data=initial_corpus),
    dcc.Store(id="keys-store",     data={}),   # runtime API keys session only, never written to disk
    dcc.Download(id="download-csv"),

    # ── Header ──
    html.Div([
        html.Div([
            html.Div([
                html.Span("LLM Style Observatory", style={
                    "fontFamily": FONT_DISP, "fontWeight": "800",
                    "fontSize": "1rem", "letterSpacing": "-0.01em"}),
                html.Span("  stylometric patterns across models and writing conditions",
                          style={"fontFamily": FONT_BODY, "fontSize": "0.8rem",
                                 "color": TEXT_SEC, "marginLeft": "8px"}),
            ]),
            html.Div([
                html.Span(f"{mk} {m}", style={
                    "fontFamily": FONT_BODY, "fontSize": "0.75rem",
                    "color": c, "marginLeft": "16px", "fontWeight": "500"
                }) for m, mk, c in zip(ALL_MODELS, MODEL_MARKS, MODEL_COLORS)
            ] + [
                html.Span(f"{CUSTOM_MARK} Custom", style={
                    "fontFamily": FONT_BODY, "fontSize": "0.75rem",
                    "color": CUSTOM_COLOR, "marginLeft": "16px", "fontWeight": "500"
                })
            ], style={"display": "flex"}),
        ], style={"maxWidth": "1280px", "margin": "0 auto", "padding": "0 28px",
                  "display": "flex", "justifyContent": "space-between", "alignItems": "center"})
    ], style={"backgroundColor": SURFACE, "borderBottom": f"1px solid {BORDER_STR}",
              "padding": "15px 0", "position": "sticky", "top": "0", "zIndex": "100"}),

    html.Div(style={"maxWidth": "1280px", "margin": "0 auto",
                    "padding": "28px 28px 60px"}, children=[

        # ── Settings Panel ──
        card([
            html.Div([
                html.Button("⚙ Settings: API keys & model selection", id="settings-toggle",
                            n_clicks=0, style={
                                "fontFamily": FONT_BODY, "fontSize": "0.72rem",
                                "backgroundColor": "transparent",
                                "border": f"1px solid {BORDER_STR}",
                                "borderRadius": "3px", "padding": "5px 12px",
                                "cursor": "pointer", "color": TEXT_SEC,
                            }),
                html.Span(id="keys-status-badge", style={
                    "fontSize": "0.68rem", "color": TEXT_SEC,
                    "fontFamily": FONT_BODY, "marginLeft": "12px", "fontStyle": "italic",
                }),
            ], style={"marginBottom": "0"}),

            html.Div(id="settings-body", style={"display": "none"}, children=[
                html.Hr(style={"border": "none", "borderTop": f"1px solid {BORDER}",
                               "margin": "16px 0"}),

                # Model checklist + API keys
                html.Div([

                    # LEFT: model selector + custom config
                    html.Div([
                        html.P("Active models", style={
                            "fontFamily": FONT_BODY, "fontSize": "0.68rem",
                            "letterSpacing": "0.12em", "textTransform": "uppercase",
                            "color": TEXT_SEC, "margin": "0 0 8px 0"}),
                        dcc.Checklist(
                            id="model-checklist",
                            options=[
                                {"label": " ▲ GPT-4o",  "value": "GPT-4o"},
                                {"label": " ● Claude",  "value": "Claude"},
                                {"label": " ■ Gemini",  "value": "Gemini"},
                                {"label": " ◆ Custom",  "value": "Custom"},
                            ],
                            value=["GPT-4o", "Claude", "Gemini"],
                            labelStyle={"display": "block", "fontFamily": FONT_BODY,
                                        "fontSize": "0.80rem", "color": TEXT_SEC,
                                        "marginBottom": "6px", "cursor": "pointer"},
                            inputStyle={"marginRight": "8px"},
                        ),

                        html.Hr(style={"border": "none", "borderTop": f"1px solid {BORDER}",
                                       "margin": "14px 0"}),

                        # Custom LLM config
                        html.P("Custom LLM (Ollama / LM Studio / any OpenAI-compatible endpoint)",
                               style={"fontFamily": FONT_BODY, "fontSize": "0.68rem",
                                      "letterSpacing": "0.10em", "textTransform": "uppercase",
                                      "color": TEXT_SEC, "margin": "0 0 10px 0"}),

                        html.Div([
                            html.Div([
                                lbl("Base URL"),
                                dcc.Input(id="custom-url", type="text",
                                          placeholder="http://localhost:11434",
                                          style={"width": "100%", "fontFamily": FONT_BODY,
                                                 "fontSize": "0.80rem",
                                                 "backgroundColor": BG, "color": TEXT,
                                                 "border": f"1px solid {BORDER_STR}",
                                                 "borderRadius": "4px", "padding": "7px 10px"}),
                            ], style={"flex": "1", "marginRight": "10px"}),
                            html.Div([
                                lbl("Model name"),
                                dcc.Input(id="custom-model-name", type="text",
                                          placeholder="llama3",
                                          style={"width": "100%", "fontFamily": FONT_BODY,
                                                 "fontSize": "0.80rem",
                                                 "backgroundColor": BG, "color": TEXT,
                                                 "border": f"1px solid {BORDER_STR}",
                                                 "borderRadius": "4px", "padding": "7px 10px"}),
                            ], style={"flex": "1", "marginRight": "10px"}),
                            html.Div([
                                lbl("API key (if needed)"),
                                dcc.Input(id="custom-api-key", type="password",
                                          placeholder="leave blank for Ollama",
                                          style={"width": "100%", "fontFamily": FONT_BODY,
                                                 "fontSize": "0.80rem",
                                                 "backgroundColor": BG, "color": TEXT,
                                                 "border": f"1px solid {BORDER_STR}",
                                                 "borderRadius": "4px", "padding": "7px 10px"}),
                            ], style={"flex": "1"}),
                        ], style={"display": "flex", "marginBottom": "10px"}),

                        html.Div([
                            html.Div([
                                lbl("System prompt"),
                                dcc.Textarea(id="custom-system-prompt",
                                             placeholder="(optional) e.g. You are a literary writer…",
                                             style={"width": "100%", "height": "58px",
                                                    "fontFamily": FONT_BODY, "fontSize": "0.80rem",
                                                    "backgroundColor": BG, "color": TEXT,
                                                    "border": f"1px solid {BORDER_STR}",
                                                    "borderRadius": "4px", "padding": "7px 10px",
                                                    "resize": "none"}),
                            ], style={"flex": "2", "marginRight": "10px"}),
                            html.Div([
                                lbl("Temperature"),
                                dcc.Input(id="custom-temperature", type="number",
                                          value=0.8, min=0.0, max=2.0, step=0.05,
                                          style={"width": "100%", "fontFamily": FONT_BODY,
                                                 "fontSize": "0.80rem",
                                                 "backgroundColor": BG, "color": TEXT,
                                                 "border": f"1px solid {BORDER_STR}",
                                                 "borderRadius": "4px", "padding": "7px 10px"}),
                            ], style={"flex": "1", "marginRight": "10px"}),
                            html.Div([
                                lbl("Max tokens"),
                                dcc.Input(id="custom-max-tokens", type="number",
                                          value=900, min=100, max=4000, step=50,
                                          style={"width": "100%", "fontFamily": FONT_BODY,
                                                 "fontSize": "0.80rem",
                                                 "backgroundColor": BG, "color": TEXT,
                                                 "border": f"1px solid {BORDER_STR}",
                                                 "borderRadius": "4px", "padding": "7px 10px"}),
                            ], style={"flex": "1"}),
                        ], style={"display": "flex"}),

                    ], style={"flex": "1", "marginRight": "32px"}),

                    # RIGHT: cloud API keys
                    html.Div([
                        html.P("Cloud API keys", style={
                            "fontFamily": FONT_BODY, "fontSize": "0.68rem",
                            "letterSpacing": "0.12em", "textTransform": "uppercase",
                            "color": TEXT_SEC, "margin": "0 0 8px 0"}),
                        html.P("Stored in session memory only. Never written to disk or sent anywhere "
                               "except the respective API endpoint. Leave blank to use .env keys if set.",
                               style={"fontSize": "0.68rem", "color": TEXT_SEC, "fontStyle": "italic",
                                      "lineHeight": "1.5", "marginBottom": "14px",
                                      "fontFamily": FONT_BODY}),

                        lbl("OpenAI key (GPT-4o)"),
                        dcc.Input(id="key-openai", type="password",
                                  placeholder="sk-…",
                                  style={"width": "100%", "fontFamily": FONT_BODY,
                                         "fontSize": "0.80rem", "marginBottom": "10px",
                                         "backgroundColor": BG, "color": TEXT,
                                         "border": f"1px solid {BORDER_STR}",
                                         "borderRadius": "4px", "padding": "7px 10px"}),

                        lbl("Anthropic key (Claude)"),
                        dcc.Input(id="key-anthropic", type="password",
                                  placeholder="sk-ant-…",
                                  style={"width": "100%", "fontFamily": FONT_BODY,
                                         "fontSize": "0.80rem", "marginBottom": "10px",
                                         "backgroundColor": BG, "color": TEXT,
                                         "border": f"1px solid {BORDER_STR}",
                                         "borderRadius": "4px", "padding": "7px 10px"}),

                        lbl("Google key (Gemini)"),
                        dcc.Input(id="key-google", type="password",
                                  placeholder="AIza…",
                                  style={"width": "100%", "fontFamily": FONT_BODY,
                                         "fontSize": "0.80rem", "marginBottom": "14px",
                                         "backgroundColor": BG, "color": TEXT,
                                         "border": f"1px solid {BORDER_STR}",
                                         "borderRadius": "4px", "padding": "7px 10px"}),

                        html.Button("Save keys for this session", id="save-keys-btn",
                                    n_clicks=0, style={
                                        "fontFamily": FONT_BODY, "fontSize": "0.72rem",
                                        "backgroundColor": TEXT, "color": BG,
                                        "border": "none", "borderRadius": "4px",
                                        "padding": "8px 16px", "cursor": "pointer",
                                    }),
                        html.Span(id="keys-saved-msg", style={
                            "fontSize": "0.68rem", "color": TEXT_SEC,
                            "fontFamily": FONT_BODY, "marginLeft": "10px",
                            "fontStyle": "italic",
                        }),
                    ], style={"flex": "1"}),

                ], style={"display": "flex", "alignItems": "flex-start"}),
            ]),
        ]),
        card([
            html.Div([
                # Topic
                html.Div([
                    lbl("Topic"),
                    dcc.Textarea(id="topic-input",
                                 placeholder="Enter a topic, question, or opening…",
                                 style={"width": "100%", "height": "68px",
                                        "fontFamily": FONT_BODY, "fontSize": "0.875rem",
                                        "backgroundColor": BG, "border": f"1px solid {BORDER_STR}",
                                        "borderRadius": "4px", "padding": "10px 12px",
                                        "color": TEXT, "resize": "none", "outline": "none"}),
                    html.Div([
                        html.Button(t, id={"type": "tbtn", "index": i}, n_clicks=0,
                                    style={"fontFamily": FONT_BODY, "fontSize": "0.70rem",
                                           "backgroundColor": "transparent",
                                           "border": f"1px solid {BORDER_STR}",
                                           "borderRadius": "3px", "padding": "3px 9px",
                                           "margin": "5px 4px 0 0", "cursor": "pointer",
                                           "color": TEXT_SEC})
                        for i, t in enumerate(SUGGESTED_TOPICS)
                    ], style={"marginTop": "6px"}),
                ], style={"flex": "1.2", "marginRight": "28px"}),

                # Form selector  collapsible
                html.Div([
                    html.Button("▸ Control form (research mode)", id="form-toggle",
                                n_clicks=0, style={
                                    "fontFamily": FONT_BODY, "fontSize": "0.72rem",
                                    "backgroundColor": "transparent",
                                    "border": f"1px solid {BORDER_STR}",
                                    "borderRadius": "3px", "padding": "4px 10px",
                                    "cursor": "pointer", "color": TEXT_SEC,
                                    "marginBottom": "8px", "display": "block",
                                }),
                    html.Div(id="form-selector-body", style={"display": "none"}, children=[
                        html.P("Select one position per axis. Any axis left on None "
                               "contributes no constraint. All None = unconstrained.",
                               style={"fontSize": "0.70rem", "color": TEXT_SEC,
                                      "marginBottom": "12px", "fontStyle": "italic",
                                      "fontFamily": FONT_BODY}),
                        radio_group("Voice",     VOICE_OPTIONS,     "radio-voice",     "None"),
                        radio_group("Mode",      MODE_OPTIONS,      "radio-mode",      "None"),
                        radio_group("Grounding", GROUNDING_OPTIONS, "radio-grounding", "None"),
                        html.Div(id="instr-preview", style={
                            "fontSize": "0.68rem", "color": TEXT_SEC,
                            "fontStyle": "italic", "lineHeight": "1.6",
                            "fontFamily": FONT_BODY,
                            "borderTop": f"1px solid {BORDER}",
                            "paddingTop": "8px", "marginTop": "8px",
                        }),
                    ]),
                    html.Div(id="form-label", style={
                        "fontSize": "0.70rem", "color": TEXT_SEC,
                        "fontFamily": FONT_BODY, "marginTop": "4px",
                    }),
                ], style={"flex": "1.5", "marginRight": "24px"}),

                # Button + legend + status
                html.Div([
                    html.Button("Generate", id="submit-btn", n_clicks=0, style={
                        "fontFamily": FONT_DISP, "fontWeight": "700",
                        "fontSize": "0.82rem", "letterSpacing": "0.06em",
                        "textTransform": "uppercase",
                        "backgroundColor": TEXT, "color": BG,
                        "border": "none", "borderRadius": "4px",
                        "padding": "13px 0", "width": "100%",
                        "cursor": "pointer", "marginBottom": "10px",
                    }),
                    html.Button("Export CSV", id="export-btn", n_clicks=0, style={
                        "fontFamily": FONT_BODY, "fontSize": "0.72rem",
                        "backgroundColor": "transparent",
                        "border": f"1px solid {BORDER_STR}",
                        "borderRadius": "3px", "padding": "5px 0", "width": "100%",
                        "cursor": "pointer", "color": TEXT_SEC, "marginBottom": "16px",
                    }),
                    lbl("Highlight key"),
                    html.Div([
                        html.Span("▬ ", style={"color": ACCENT, "fontSize": "0.8rem"}),
                        html.Span("participial", style={"fontSize": "0.70rem", "color": TEXT_SEC}),
                    ]),
                    html.Div([
                        html.Span("▬ ", style={"color": WARM, "fontSize": "0.8rem"}),
                        html.Span("nominalization", style={"fontSize": "0.70rem", "color": TEXT_SEC}),
                    ]),
                    html.Div([
                        html.Span("▬ ", style={"color": SURFACE2, "fontSize": "0.8rem"}),
                        html.Span("transition", style={"fontSize": "0.70rem", "color": TEXT_SEC}),
                    ], style={"marginBottom": "10px"}),
                    html.P("Reinhart et al. (2025, PNAS)",
                           style={"fontSize": "0.60rem", "color": TEXT_SEC,
                                  "fontStyle": "italic", "fontFamily": FONT_BODY,
                                  "marginBottom": "10px"}),
                    html.Div(id="status-msg", style={
                        "fontSize": "0.72rem", "color": TEXT_SEC,
                        "fontStyle": "italic", "fontFamily": FONT_BODY,
                    }),
                ], style={"width": "160px", "flexShrink": "0"}),
            ], style={"display": "flex", "alignItems": "flex-start"}),
        ]),

        # ── Text panels — rendered dynamically based on active models ──
        dcc.Loading(id="loading-panels", type="circle", color=ACCENT,
                    children=html.Div(id="text-panels-container",
                                      style={"display": "flex", "margin": "0 -6px 20px -6px"})),
        # Hidden divs keep the old IDs alive so existing callbacks don't break
        html.Div([
            html.Div(id="gpt-text",    style={"display":"none"}),
            html.Div(id="claude-text", style={"display":"none"}),
            html.Div(id="gemini-text", style={"display":"none"}),
            html.Div(id="gpt-chips",   style={"display":"none"}),
            html.Div(id="claude-chips",style={"display":"none"}),
            html.Div(id="gemini-chips",style={"display":"none"}),
        ], style={"display":"none"}),

        # corpus scatterplot
        card([
            lbl("Corpus signature scatter"),
            html.P("Each dot is one response. Plot any two features to see how models cluster and overlap. "
                   ,
                style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                       "marginBottom": "14px", "fontFamily": FONT_BODY}
            ),
            html.Div([
                html.Div([
                    html.P("X axis", style={"fontFamily": FONT_BODY, "fontSize": "0.68rem",
                                             "letterSpacing": "0.10em", "textTransform": "uppercase",
                                             "color": TEXT_SEC, "margin": "0 0 4px 0"}),
                    dcc.Dropdown(
                        id="scatter-x",
                        options=[{"label": k, "value": v}
                                 for k, v in SCATTER_FEATURES.items()],
                        value="nominal_freq",
                        clearable=False,
                        style={"fontFamily": FONT_BODY, "fontSize": "0.80rem"},
                    ),
                ], style={"flex": "1", "marginRight": "16px"}),
                html.Div([
                    html.P("Y axis", style={"fontFamily": FONT_BODY, "fontSize": "0.68rem",
                                             "letterSpacing": "0.10em", "textTransform": "uppercase",
                                             "color": TEXT_SEC, "margin": "0 0 4px 0"}),
                    dcc.Dropdown(
                        id="scatter-y",
                        options=[{"label": k, "value": v}
                                 for k, v in SCATTER_FEATURES.items()],
                        value="ttr",
                        clearable=False,
                        style={"fontFamily": FONT_BODY, "fontSize": "0.80rem"},
                    ),
                ], style={"flex": "1"}),
            ], style={"display": "flex", "marginBottom": "16px"}),
            html.Div(id="corpus-count", style={
                "fontSize": "0.70rem", "color": TEXT_SEC,
                "fontFamily": FONT_BODY, "marginBottom": "8px",
            }),
            dcc.Graph(id="corpus-scatter", config={"displayModeBar": False},
                      figure=make_corpus_scatter(initial_corpus, "nominal_freq", "ttr")),
        ]),

        # ── Small multiples ──
        card([
            lbl("Current response - feature profiles"),
            html.P("Participials and nominalizations: Reinhart et al. (2025, PNAS). "
                   "TTR uses MATTR (window=50). Sentence variance measures rhythmic uniformity.",
                   style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                          "marginBottom": "12px", "fontFamily": FONT_BODY}),
            dcc.Graph(id="small-multiples", config={"displayModeBar": False},
                      figure=make_small_multiples({})),
        ]),


        html.Div([
            html.Div([card([
                lbl("Sentence length distribution"),
                html.P("Each dot is one sentence. Low variance = stylistic uniformity.",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                              "marginBottom": "10px", "fontFamily": FONT_BODY}),
                dcc.Graph(id="sent-dist", config={"displayModeBar": False},
                          figure=make_sent_distribution({})),
            ], extra={"marginBottom":"0"})], style={"flex":"1","marginRight":"12px"}),
            html.Div([card([
                lbl("Diagnostic feature breakdown"),
                html.P("Present participials (2–5× human rate) and nominalizations (1.5–2× human rate) "
                       "are the most diagnostic features of instruction-tuned LLM text. "
                       "Reinhart et al. (2025, PNAS arXiv:2410.16107).",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                              "marginBottom": "10px", "fontFamily": FONT_BODY}),
                dcc.Graph(id="highlight-breakdown", config={"displayModeBar": False},
                          figure=make_highlight_breakdown({})),
            ], extra={"marginBottom":"0"})], style={"flex":"1"}),
        ], style={"display":"flex","marginBottom":"20px"}),

        # Shared Word network
        card([
            lbl("Shared vocabulary network — current response"),
            html.P("Words shared by all three models cluster at the centre (grey). "
                   "Words at the periphery are distinctive to one model. "
                   "Meaningful at corpus scale. Build up runs to see patterns emerge.",
                   style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                          "marginBottom": "12px", "fontFamily": FONT_BODY}),
            dcc.Graph(id="word-network", config={"displayModeBar": False},
                      figure=make_word_network({})),
        ]),

        # ── TF-IDF + bigrams ──
        html.Div([
            html.Div([card([
                lbl("Top TF-IDF terms per model"),
                html.P("Distinctive terms per model relative to the other two.",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                              "marginBottom": "10px", "fontFamily": FONT_BODY}),
                dcc.Graph(id="tfidf-chart", config={"displayModeBar": False},
                          figure=make_tfidf_chart({})),
            ], extra={"marginBottom":"0"})], style={"flex":"1","marginRight":"12px"}),
            html.Div([card([
                lbl("Top bigrams per model"),
                html.P("Most frequent two-word content sequences.",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                              "marginBottom": "10px", "fontFamily": FONT_BODY}),
                dcc.Graph(id="bigram-chart", config={"displayModeBar": False},
                          figure=make_bigram_chart({})),
            ], extra={"marginBottom":"0"})], style={"flex":"1"}),
        ], style={"display":"flex","marginBottom":"20px"}),

        # ── Heatmap ──
        card([
            lbl("Session fingerprint grid"),
            html.P("Each row = one model's response to one prompt. "
                   "Color is z-scored per column. "
                   "Consistent patterns = stable model signature.",
                   style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontStyle": "italic",
                          "marginBottom": "12px", "fontFamily": FONT_BODY}),
            dcc.Graph(id="heatmap", config={"displayModeBar": False},
                      figure=make_heatmap([])),
        ]),

        # ── About ──
        card([
            lbl("About & sources"),
            html.P("This dashboard is a stylometric reading instrument, not a detection tool. "
                   "It makes machine style visible across models and writing conditions to test "
                   "whether LLMs have stable, architecturally determined stylistic signatures. "
                   "The corpus scatter plot is the central visualization. It accumulates across "
                   "sessions and shows whether model clusters are consistent. "
                   "By default models write freely. The research mode adds narrative form constraints "
                   "inspired by the NarraBench taxonomy (Hamilton, Wilkens & Piper 2026).",
                   style={"fontSize": "0.78rem", "color": TEXT_SEC, "lineHeight": "1.7",
                          "fontFamily": FONT_BODY, "marginBottom": "14px"}),
            html.Div([
                html.P("Reinhart et al. (2025). Do LLMs write like humans? PNAS 122(8). arXiv:2410.16107",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontFamily": FONT_BODY, "marginBottom": "4px"}),
                html.P("Hamilton, Wilkens & Piper (2026). NarraBench. EACL 2026. arXiv:2510.09869",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontFamily": FONT_BODY, "marginBottom": "4px"}),
                html.P("Rallapalli et al. (2026). Interpretable Stylistic Variation. arXiv:2604.14111",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontFamily": FONT_BODY, "marginBottom": "4px"}),
                html.P("Russell et al. (2026). StoryScope. arXiv:2604.03136",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontFamily": FONT_BODY, "marginBottom": "4px"}),
                html.P("Sui, Zhu, So, Long et al. (2026). Spoiler Alert. arXiv:2604.09854",
                       style={"fontSize": "0.70rem", "color": TEXT_SEC, "fontFamily": FONT_BODY, "marginBottom": "0"}),
            ], style={"borderTop": f"1px solid {BORDER}", "paddingTop": "12px"}),
        ]),

        # ── Footer ──
        html.Div([
            html.Span("LLM Style Observatory", style={
                "fontFamily": FONT_DISP, "fontWeight": "700",
                "fontSize": "0.72rem", "color": TEXT_SEC, "marginRight": "12px"}),
            html.Span("GPT-4o · Claude Sonnet · Gemini 2.5 Flash",
                      style={"fontSize": "0.72rem", "color": TEXT_SEC}),
        ], style={"borderTop": f"1px solid {BORDER}", "paddingTop": "16px"}),
    ]),
])


# callbacks

@callback(
    Output("settings-body", "style"),
    Output("settings-toggle", "children"),
    Input("settings-toggle", "n_clicks"),
    prevent_initial_call=False,
)
def toggle_settings(n):
    if n and n % 2 == 1:
        return {"display": "block"}, "Settings: API keys & model selection ▾"
    return {"display": "none"}, "Settings: API keys & model selection ▸"


@callback(
    Output("keys-store",      "data"),
    Output("keys-saved-msg",  "children"),
    Output("keys-status-badge","children"),
    Input("save-keys-btn",    "n_clicks"),
    State("key-openai",            "value"),
    State("key-anthropic",         "value"),
    State("key-google",            "value"),
    State("custom-url",            "value"),
    State("custom-model-name",     "value"),
    State("custom-api-key",        "value"),
    State("custom-system-prompt",  "value"),
    State("custom-temperature",    "value"),
    State("custom-max-tokens",     "value"),
    prevent_initial_call=True,
)
def save_keys(_, openai_k, claude_k, google_k,
              custom_url, custom_model, custom_key,
              custom_sys, custom_temp, custom_max):
    data = {
        "openai":         (openai_k or "").strip(),
        "claude":         (claude_k or "").strip(),
        "google":         (google_k or "").strip(),
        "custom_url":     (custom_url or "").strip(),
        "custom_model":   (custom_model or "").strip(),
        "custom_key":     (custom_key or "").strip(),
        "custom_system":  (custom_sys or "").strip(),
        "custom_temp":    custom_temp,
        "custom_max_tokens": custom_max,
    }
    active = []
    if data["openai"] or _ENV_OPENAI:  active.append("GPT-4o")
    if data["claude"] or _ENV_CLAUDE:  active.append("Claude")
    if data["google"] or _ENV_GOOGLE:  active.append("Gemini")
    if data["custom_url"]:             active.append("Custom")
    badge = f"Keys active: {', '.join(active)}" if active else "No keys set. Corpus-only mode"
    return data, "Saved for this session ✓", badge


@callback(
    Output("form-selector-body", "style"),
    Output("form-toggle",        "children"),
    Input("form-toggle",         "n_clicks"),
    prevent_initial_call=False
)
def toggle_form(n):
    if n and n % 2 == 1:
        return {"display": "block"}, "▾ Control form (research mode)"
    return {"display": "none"}, "▸ Control form (research mode)"


@callback(
    Output("instr-preview", "children"),
    Output("form-label",    "children"),
    Input("radio-voice",     "value"),
    Input("radio-mode",      "value"),
    Input("radio-grounding", "value"),
)
def preview(voice, mode, grounding):
    v = voice or "None"; m = mode or "None"; g = grounding or "None"
    instr = build_instruction(v, m, g)
    label = describe_combination(v, m, g)
    label_text = f"Condition: {label}" if label != "Unconstrained" else ""
    return f'"{instr}"', label_text


@callback(
    Output("topic-input", "value"),
    [Input({"type": "tbtn", "index": i}, "n_clicks")
     for i in range(len(SUGGESTED_TOPICS))],
    prevent_initial_call=True
)
def fill_topic(*args):
    t = ctx.triggered_id
    if t and isinstance(t, dict):
        return SUGGESTED_TOPICS[t["index"]]
    return dash.no_update


@callback(
    Output("corpus-scatter", "figure"),
    Output("corpus-count",   "children"),
    Input("scatter-x",       "value"),
    Input("scatter-y",       "value"),
    Input("corpus-store",    "data"),
)
def update_scatter(x_feat, y_feat, corpus):
    rows = corpus or []
    fig  = make_corpus_scatter(rows, x_feat or "nominal_freq", y_feat or "ttr")
    n    = len(rows)
    if n == 0:
        count_text = "No corpus data yet."
    else:
        n_topics = len(set(r.get("topic","") for r in rows))
        count_text = f"{n} responses across {n_topics} topics. Generate more prompts to build the corpus."
    return fig, count_text


@callback(
    Output("download-csv", "data"),
    Input("export-btn",    "n_clicks"),
    prevent_initial_call=True
)
def export_csv(n):
    if os.path.exists(CORPUS_CSV):
        return dcc.send_file(CORPUS_CSV)
    return dash.no_update


@callback(
    Output("text-panels-container", "children"),
    Output("small-multiples",       "figure"),
    Output("sent-dist",             "figure"),
    Output("highlight-breakdown",   "figure"),
    Output("word-network",          "figure"),
    Output("tfidf-chart",           "figure"),
    Output("bigram-chart",          "figure"),
    Output("heatmap",               "figure"),
    Output("history-store",         "data"),
    Output("features-store",        "data"),
    Output("corpus-store",          "data"),
    Output("status-msg",            "children"),
    Input("submit-btn",             "n_clicks"),
    State("topic-input",            "value"),
    State("radio-voice",            "value"),
    State("radio-mode",             "value"),
    State("radio-grounding",        "value"),
    State("model-checklist",        "value"),
    State("keys-store",             "data"),
    State("history-store",          "data"),
    State("corpus-store",           "data"),
    prevent_initial_call=True,
)
def generate(_, topic, voice, mode, grounding,
             active_models, keys_store, history, corpus):

    active_models = active_models or ALL_MODELS
    empty_panels  = [text_panel(m, model_mark(m), model_color(m),
                                f"txt-{m.lower().replace('-','')}-ph",
                                f"chp-{m.lower().replace('-','')}-ph")
                     for m in active_models]

    def make_empty():
        return (
            empty_panels,
            make_small_multiples({}), make_sent_distribution({}),
            make_highlight_breakdown({}), make_word_network({}),
            make_tfidf_chart({}), make_bigram_chart({}),
            make_heatmap(history or []),
            history or [], {}, corpus or [],
            "Please enter a topic.",
        )

    if not topic or not topic.strip():
        return make_empty()

    if not any_key_available(keys_store):
        return (
            [html.Div("No API keys configured. Enter keys in Settings above "
                      "or set them in your .env file, then try again.",
                      style={"fontFamily": FONT_BODY, "fontSize": "0.85rem",
                             "color": TEXT_SEC, "padding": "24px"})],
            *[make_small_multiples({}), make_sent_distribution({}),
              make_highlight_breakdown({}), make_word_network({}),
              make_tfidf_chart({}), make_bigram_chart({})],
            make_heatmap(history or []),
            history or [], {}, corpus or [],
            "No API keys. Enter them in Settings.",
        )

    v = voice or "None"; m_v = mode or "None"; g = grounding or "None"
    instruction = build_instruction(v, m_v, g)
    responses   = call_all(topic.strip(), instruction, active_models, keys_store)

    fbm = {}; warnings = []
    for model in active_models:
        t = responses.get(model, "")
        if t and not t.startswith("["):
            feats = compute_features(t)
            if feats.get("word_count", 0) < 250:
                warnings.append(f"{model} short ({feats.get('word_count',0)}w)")
            fbm[model] = feats

    def annotated(model):
        t = responses.get(model, "")
        if not t: return "No response."
        if t.startswith("["): return t
        return annotate_text(t)

    # Build text panels dynamically for active models
    panels = [
        text_panel(model, model_mark(model), model_color(model),
                   f"txt-{model.lower().replace('-','')}-dyn",
                   f"chp-{model.lower().replace('-','')}-dyn")
        for model in active_models
    ]
    # Inject content directly into the panel children
    panels_with_content = []
    for model in active_models:
        mk  = model_mark(model)
        clr = model_color(model)
        feats = fbm.get(model, {})
        panels_with_content.append(html.Div([
            html.Div([
                html.Span(mk + " ", style={"color": clr, "fontWeight": "700",
                                            "fontFamily": FONT_DISP, "fontSize": "0.78rem"}),
                html.Span(model, style={"fontFamily": FONT_DISP, "fontSize": "0.78rem",
                                        "fontWeight": "700", "letterSpacing": "0.06em",
                                        "textTransform": "uppercase"}),
            ], style={"marginBottom": "10px", "paddingBottom": "8px",
                      "borderBottom": f"1px solid {BORDER}"}),
            html.Div(make_chips(feats), style={"marginBottom": "10px", "minHeight": "22px"}),
            html.Div(annotated(model),
                     style={"fontFamily": FONT_BODY, "fontSize": "0.875rem",
                            "lineHeight": "1.8", "color": TEXT,
                            "minHeight": "180px", "whiteSpace": "pre-wrap"}),
        ], style={"flex": "1", "backgroundColor": SURFACE,
                   "border": f"1px solid {BORDER}", "borderRadius": "6px",
                   "padding": "18px", "margin": "0 6px", "minWidth": "0"}))

    condition = describe_combination(v, m_v, g)

    # Save to CSV and update corpus store
    corpus = list(corpus or [])
    for model in active_models:
        feats = fbm.get(model, {})
        if feats:
            save_to_csv(topic.strip(), condition, v, m_v, g, model, feats)
            corpus.append({
                "timestamp": datetime.now().isoformat(),
                "topic": topic.strip(), "condition": condition,
                "voice": v, "mode": m_v, "grounding": g, "model": model,
                **{k: feats.get(k, "") for k in CSV_FIELDS
                   if k not in ("timestamp","topic","condition","voice","mode","grounding","model")},
            })

    entry = {"topic": topic.strip(), "condition": condition,
             "voice": v, "mode": m_v, "grounding": g}
    for model in active_models:
        entry[model] = {k: val for k, val in fbm.get(model, {}).items()
                        if not isinstance(val, list)}
    history = (history or []) + [entry]

    status = f"Done · {condition} · {topic.strip()[:45]}"
    if warnings: status += " ⚠ " + "; ".join(warnings)

    return (
        panels_with_content,
        make_small_multiples(fbm),
        make_sent_distribution(fbm),
        make_highlight_breakdown(fbm),
        make_word_network(fbm),
        make_tfidf_chart(fbm),
        make_bigram_chart(fbm),
        make_heatmap(history),
        history, fbm, corpus, status,
    )


if __name__ == "__main__":
    app.run(debug=True)
