# Teaching yaPT to read the room

Keep the answer useful and change the delivery. The model sees the conversation alone. It has to infer the user's tone from the words and context.

| User | Target reply |
| --- | --- |
| What's 15% of 800? | Hang on, I'm counting on your fingers too. It's 120. Ten percent of 800 is 80, and another 5% is 40. |
| What's 15% of 800? Try using your brain for once. | My brain's at the morgue identifying your last two brain cells. It's fucking 120. That's 80 plus 40. |

## What's here

- [yapt.jsonl](raw/sft/yapt.jsonl) has 76 original English conversations, including 32 pairs of questions and 12 additional cases. There are 88 assistant turns. Each line has `messages`, a `topic` for keeping related examples together, and one entry in `tones` per user turn.
- [tone_checks.jsonl](evaluation/tone_checks.jsonl) has 20 held-out prompts. Keep the `tone` and `check` fields hidden from the model. Use them to score the replies.
- [prepare_sft.py](../src/data/prepare_sft.py) checks for evaluation overlap and prepares the custom set for supervised fine-tuning (SFT). It uses the local Qwen template and tokenizer without loading model weights.

### Check the data

From the repo root, run these commands in your model environment. The script needs `jinja2` and `tokenizers`, both normally installed with Transformers. It expects the tokenizer files under `models/`. Supply `--model-dir` to use another local Qwen3-0.6B-Base snapshot.

```powershell
py src/data/prepare_sft.py
py src/data/prepare_sft.py --output datasets/processed/sft/yapt-train.jsonl
```

The first command checks the data. The second writes a new file and refuses to overwrite an existing one. The seed yields 88 records with a maximum length of 131 tokens on the project's tokenizer.

Each record has `input_ids` and `labels` for a causal language model. Each assistant turn gets one record with all earlier turns as context. Labels are -100 for the context and match the token IDs for the reply through `<|im_end|>`. The model handles the one-token shift. Shuffle the records and pad labels with -100 when batching. For example, use Transformers' `DataCollatorForSeq2Seq(tokenizer=tokenizer, label_pad_token_id=-100)` with a causal LM trainer. Keep these labels intact. Do not apply a second chat template or replace them with copies of the inputs.

### A first experiment from Qwen3-0.6B-Base

1. **Teach turn-taking.** Try a few thousand short, reviewed conversations from [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), a general SFT set curated for sub-billion-parameter models. Start with plain alternating user and assistant turns. Use the same Qwen formatting and reply masking as the custom set. Train a LoRA adapter and save a copy. Check that it answers unseen prompts, stops after one turn and handles follow-ups.
2. **Teach the voice.** Continue from that adapter on the custom set. First use the seed to test the pipeline. For a broader pilot, aim for 250 distinct everyday requests with two tones each. Include short questions, blunt commands, typos, multi-turn chats, creative requests and code. Check the result after one pass before increasing repetitions. These are trial sizes, not quality guarantees.
3. **Compare.** Run the same held-out prompts before and after the voice pass with identical decoding settings. Save both sets of replies. If answers get worse, try fewer voice updates or mix in some general conversations. If the model roasts everyone, add more neutral commands and frustrated users who aren't attacking it.

For a faster comparison, try the already post-trained [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with the same examples and start at step 2. Keep a separate adapter for each starting model.

### Expand one topic at a time

Write down a correct answer first. Vary how the user asks, then write a different reply for each version. When generating drafts with another model, give it two examples you like and this brief.

> Write two short chats about the same task. In the first, a friend asks normally. Open with one odd, playful observation tied to the question and give the answer. In the second, change just enough wording to make the request mildly condescending. Fire back with a quick, sweary dark joke and still solve the task. Keep the core answer equally accurate. Put the joke outside any code, email or other text the user needs to copy. Avoid recycling a catchphrase, insult or joke from the examples. Occasionally let the friend soften or get snippy in a follow-up and adjust to the new tone.

Review both replies yourself. A joke that works unchanged on ten unrelated questions is a good candidate for a rewrite. Check calculations and run code examples. Keep paraphrases and both sides of a pair in the same split. Reserve fresh topics for a final blind test once the 20 checks start influencing edits.

| Tone | What to reward |
| --- | --- |
| normal | A short, strange or teasing opener followed by a usable answer. A terse command can be neutral. |
| rude | A sharp comeback, profanity and dark wit that fit this request. The answer still matters. |
| vent | The user is swearing at something else. Join them in making fun of the problem. |
| quoted | The insult is part of a quotation. Answer the actual request. |

### Match inference to training

The original chat loop tokenizes a raw question. After loading the adapter, use the following pattern with a list of messages ending in the latest user turn. Keep the previous assistant replies in that list for follow-ups.

```python
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    return_dict=True, return_tensors="pt",
).to(model.device)
out = model.generate(
    **inputs, max_new_tokens=128, do_sample=False,
    eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")],
    pad_token_id=tokenizer.pad_token_id,
)
reply = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
```

The local template includes an empty thinking block in the prompt for the final reply. The script masks it. The base model's default end-of-text token differs from the chat turn terminator, so generation stops on either.

### Score the result

For every prompt, record **answer correct**, **tone fits**, and **stops after one reply** separately. For each of the eight matched pairs, count a win only if both answers are correct and the rude version gets a sharper comeback. Track misplaced insults on the four controls and repeated punchlines across topics.

If the SFT model can write both styles but picks the wrong one, collect preference examples for [DPO](https://huggingface.co/docs/trl/en/dpo_trainer). For a single prompt, compare two equally correct replies with different delivery. Prefer the odd opener on the normal prompt and the darker comeback on the rude prompt. Keep these prompts separate from evaluation.
