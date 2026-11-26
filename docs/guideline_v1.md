# Sentiment Annotation Guideline — version 1 (before the pilot)

CENG442 Assignment 1 · Group NN · Turkish dialogue corpus

> **How to use this draft.** The rules below are a starting point. Every `«…»` slot must be
> filled with a turn **from your own corpus** (dialogue id + turn id). The assignment asks for
> at least three examples per label. Export this file to `guideline_v1.pdf` **before** the
> pilot and do not change it afterwards. Write the revised version in `guideline_v2.md`, with
> the change log at the end.

## 1. Task

Each turn gets exactly one label: **positive**, **negative** or **neutral**. The label is the
sentiment that **the speaker expresses in this turn**: their feeling or evaluation, toward
anything (the food, another person, the situation, themselves). It is not the sentiment of the
topic, and it is not how the listener might feel.

Read every dialogue **from the first turn, in order**. Judge each turn in the context of what
came before it. Never look at the other annotator's labels. Never use an LLM, a sentiment
lexicon or any other tool to suggest a label.

## 2. Labels

**positive**: the speaker shows a favourable feeling or evaluation: liking, praise, joy,
gratitude, enthusiasm, agreement with a positive evaluation, warm affection.

| id | turn | why |
|---|---|---|
| «D__#__» | «…» | «…» |
| «D__#__» | «…» | «…» |
| «D__#__» | «…» | «…» |

**negative**: the speaker shows an unfavourable feeling or evaluation: complaint, criticism,
anger, sadness, disappointment, worry, disgust, or agreement with a negative evaluation.

| id | turn | why |
|---|---|---|
| «D__#__» | «…» | «…» |
| «D__#__» | «…» | «…» |
| «D__#__» | «…» | «…» |

**neutral**: no clear feeling or evaluation. This covers information, plans, neutral questions,
instructions, fillers and backchannels with no evaluative content. *Neutral is not "I am not
sure".* If a turn shows a sentiment, even a weak one, choose positive or negative.

| id | turn | why |
|---|---|---|
| «D__#__» | «…» | «…» |
| «D__#__» | «…» | «…» |
| «D__#__» | «…» | «…» |

## 3. Decision procedure

1. Does the speaker express a feeling or an evaluation in this turn, either in the words or
   through context (rules R1–R10)? If not, choose **neutral**.
2. If yes, is it favourable or unfavourable for the speaker? Choose **positive** or **negative**.
3. If the turn holds both, apply R7 (mixed opinions).

## 4. Rules for hard cases

**R1. Short replies that take their sentiment from the previous turn.** "Aynen ya.",
"Kesinlikle.", "Hı hı, öyle." and "Evet ya" agree with the previous turn. If the previous
turn is evaluative, the reply carries the **same** sentiment. Example: "Ekmek taş gibi ama."
(negative) → "Aynen ya." = **negative**. If the previous turn is factual, the reply is
**neutral**. «own example»

**R2. Backchannels.** "Hı hı", "evet", "tamam" or "anladım" with no evaluative previous turn
only signal that the speaker is listening, so they are **neutral**. "Süper!" or "Oh be!" are
evaluations, not backchannels. «own example»

**R3. Teasing between friends.** Label the speaker's attitude, not the literal words.
Affectionate teasing with laughter ("Sen de hiç değişmedin ya [laughs]") is **positive** when
the tone is clearly friendly. It is **negative** only when there is real criticism or
annoyance. When unsure, check the other speakers' reactions in the next turns. «own example»

**R4. Sarcasm and irony.** Label the **intended** meaning. "Ne güzel, yine otobüsü kaçırdık."
= **negative**. Signals: a positive word in an obviously bad situation, "tabii canım",
"çok güzel (!)", an eye-roll emoji. «own example»

**R5. Politeness formulas.** Ritual phrases such as "teşekkürler", "rica ederim", "kolay gelsin",
"afiyet olsun", "görüşürüz", "iyi akşamlar" or "geçmiş olsun" are **neutral** when purely
routine. They are **positive** when the speaker adds real warmth or emphasis ("Çok çok
teşekkür ederim, hayatımı kurtardın!"). «own example»

**R6. Questions.** Information questions are **neutral** ("Saat kaçta geliyorsun?").
Questions that carry an evaluation take that evaluation: "Bu ne biçim servis ya?" =
**negative**, "Ne kadar tatlı değil mi?" = **positive**. «own example»

**R7. Mixed opinions.** Choose the sentiment that **dominates** or comes **last as the
conclusion**. After "ama/fakat/yine de" the second part usually wins: "Yemek güzeldi ama çok
pahalıydı." = **negative**. If the two parts are truly balanced, choose **neutral** and write a
note. «own example»

**R8. Turns with only [laughs], [unclear] or [pause].** A turn that is only `[laughs]` follows
the mood of the previous turn: laughing at a joke or at good news is **positive**, and nervous
or bitter laughter at bad news is **negative**. A turn that is only `[unclear]` or `[pause]` is
always **neutral**. «own example»

**R9. Emojis that contradict the words.** The emoji usually shows the intended tone. "Harika
😒" = **negative** (sarcasm). "Of yine sınav var 😂" is **neutral** or **positive**, depending
on whether the speaker is amused or stressed. Use the dialogue context. 😂 alone after a joke
is **positive**. «own example»

**R10. Reported speech.** Label the speaker's own attitude. "[NAME] çok sinirlendi dedi" is
**neutral** when the speaker just reports it, and **negative** when the speaker clearly shares
or shows the annoyance. «own example»

**R11. Media placeholders.** `[image]`, `[sticker]` or `[voice message]` alone are
**neutral**, unless the context makes the sentiment explicit (for example a sticker sent as a
reply to good news). «own example»

**R12. Swearing.** Swearing aimed at something bad is **negative**. Swearing used as an
intensifier in praise ("… gibi güzel olmuş") is **positive**.

## 5. Practical notes

- Use the `note` column for any turn you hesitate on. These notes feed the pilot discussion.
- Do not change your labels after you see the other annotator's labels. Adjudication happens
  separately, with a third member.
