# DineshGilfoyle — Teaching a GPT to Impersonate Your Friend

Ever wished your friend would reply faster? Or at all?  
This project trains a small GPT on your WhatsApp chat history and generates replies that sound exactly like your friend — typos, slang, existential one-liners and all.

Inspired by Andrej Karpathy's nanoGPT. Built out of boredom, curiosity, and one too many "seen" with no reply.

---

## What it does

- Parses and cleans your WhatsApp exported chat
- Trains a character-level GPT on the conversation
- Generates replies in your friend's texting style
- Preserves their slang, short forms, emojis, and general unhinged energy
- Does not judge you for having 15k messages with one person

---

## Project Structure

```
├── chat/                  drop your WhatsApp .txt export here
│   └── cleaned/           auto generated after chatClean.py
├── data/                  tokenized training data
├── checkpoints/           saved model weights
├── chatClean.py           cleans raw WhatsApp export
├── dataset.py             builds vocab, encodes chat to numbers
├── model.py               GPT model definition
├── train.py               training loop
├── generate.py            test the trained model
├── bot.py                 chat with your AI friend in terminal
└── README.md              you are here
```

---

## How to Replicate

### 1. Export your WhatsApp chat

Open WhatsApp → Chat → Three dots → Export Chat → Without Media  
Drop the `.txt` file into the `chat/` folder.  
The "Without Media" part is important. Nobody needs 4GB of blurry memes to train a language model.

### 2. Setup

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install torch numpy
```

### 3. Clean the chat

```bash
python chatClean.py
```

Removes system messages, media placeholders, missed call lines.  
Keeps everything real — every insult, every one word reply, every "haan bhai".

### 4. Prepare the dataset

```bash
python dataset.py
```

Builds vocabulary, encodes the entire chat into numbers, splits into train and val sets.  
Your friendship, now reduced to integers. Beautiful.

### 5. Train the model

```bash
python train.py
```

Watch the loss drop. Feel like a researcher. You are not, but still.  
If val loss goes up while train loss keeps dropping, your model is memorizing not learning — see the table below.

### 6. Test generation

```bash
python generate.py
```

Update `your_name` and `friend_name` in `generate.py` to match names exactly as they appear in your chat file.

### 7. Chat in terminal

```bash
python bot.py
```

Type your message, get a reply. Finally, a friend who always responds.

---

## Choosing the Right Model Size

This is the part nobody tells you upfront. Model size should match your data size.  
Too big a model on too little data and it just memorizes your entire chat and repeats it back.  
Which is either overfitting or a really bad friend, hard to tell.

| Messages | embed_dim | num_heads | num_layers | dropout | max_steps |
|----------|-----------|-----------|------------|---------|-----------|
| < 20k    | 128       | 4         | 4          | 0.3     | 2000      |
| 20k–50k  | 256       | 4         | 6          | 0.25    | 5000      |
| 50k–100k | 384       | 6         | 6          | 0.2     | 7000      |
| 100k+    | 512       | 8         | 8          | 0.2     | 10000     |

`ckpt_best.pt` is saved automatically at the lowest val loss. Use that one, not the last one.

---

## Future Ideas

- **WhatsApp webhook** — hook into WhatsApp Web so the bot auto replies when your friend messages you, with a random delay so it feels human and not suspicious
- **Per speaker model** — train a separate model on just your friend's messages for sharper, more focused output
- **Fine tune on GPT-2** — use a small pretrained model as the base and fine tune on your chat. Much better quality with less data. The lazy but smart approach.
- **Voice replies** — generate audio using a TTS model trained on voice notes. At that point you have fully replaced your friend. Cheaper too.
- **Group chat bot** — train on a group chat with multiple speakers, build an entire fake friend group. For when one AI friend is not enough.

---

## Honest Disclaimer

The model does not actually understand anything.  
It learned that after "sun be" your friend usually says something unhinged.  
Which, if you think about it, is just pattern recognition. Same thing your friend does.

---

## Credits

- [Andrej Karpathy — nanoGPT](https://github.com/karpathy/nanoGPT) for the architecture and the inspiration
- My friend Ritik, for texting enough nonsense to make this trainable