import re
from pathlib import Path


TIMESTAMP_RE = re.compile(
    r"^(\[?\d{1,2}/\d{1,2}/\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?\]?\s*-?\s*)"
    r"([^:]+):\s(.*)"
)

SYSTEM_NOISE = re.compile(
    r"messages and calls are end.to.end encrypted|"
    r"<media omitted>|image omitted|video omitted|audio omitted|"
    r"sticker omitted|document omitted|gif omitted|contact card omitted|"
    r"missed voice call|missed video call|voice call|video call|"
    r"you deleted this message|this message was deleted|"
    r"null|changed the subject|changed this group|"
    r"added you|left$|joined using this group",
    re.IGNORECASE,
)


def parse_chat(raw_lines):
    messages = []
    current = None

    for line in raw_lines:
        line = line.rstrip("\n")
        match = TIMESTAMP_RE.match(line)

        if match:
            if current:
                messages.append(current)
            timestamp = match.group(1).strip()
            speaker   = match.group(2).strip()
            text      = match.group(3).strip()
            current   = {"timestamp": timestamp, "speaker": speaker, "message": text}
        else:
            stripped = line.strip()
            if current and stripped:
                current["message"] += "\n" + stripped

    if current:
        messages.append(current)

    return messages


def clean_messages(messages):
    cleaned = []
    for msg in messages:
        text = msg["message"].strip()
        if not text:
            continue
        if SYSTEM_NOISE.search(text):
            continue
        cleaned.append(msg)
    return cleaned


def save_cleaned(messages, path):
    lines = [f"[{msg['timestamp']}] {msg['speaker']}: {msg['message']}" for msg in messages]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved -> {path}  ({len(messages)} messages)")


def save_training_format(messages, path):
    lines = [f"{msg['speaker']}: {msg['message']}" for msg in messages]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved -> {path}")


def process_file(txt_path, out_dir):
    print(f"processing: {txt_path.name}")
    raw      = txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    messages = parse_chat(raw)
    cleaned  = clean_messages(messages)

    print(f"  raw: {len(messages)}  after clean: {len(cleaned)}  removed: {len(messages) - len(cleaned)}")

    stem = txt_path.stem
    save_cleaned(cleaned,         out_dir / f"{stem}_cleaned.txt")
    save_training_format(cleaned, out_dir / f"{stem}_train.txt")


def main():
    chat_dir = Path("chat")
    out_dir  = chat_dir / "cleaned"
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_files = list(chat_dir.glob("*.txt"))
    if not txt_files:
        print("no .txt files found in ./chat/")
        return

    for f in txt_files:
        process_file(f, out_dir)

    print("\ndone. check chat/cleaned/")
    print("  *_cleaned.txt  -> with timestamps")
    print("  *_train.txt    -> plain speaker: message  (use this for training)")


if __name__ == "__main__":
    main()