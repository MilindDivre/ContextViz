# The Context Olympics: Skills vs Agents vs Tools (and Who Wins Your Budget)

If your LLM feels fast one moment and sluggish the next, you are not imagining it. The model does not just read your user prompt. It also eats every instruction you stack on top: skills, agent rules, and tool schemas. That overhead is the hidden tax on your context window, latency, and spend.

So I ran a race.

Three runners. Same task. Same model. Same output budget. Different levels of instructions. And yes, there is a podium.

## The race lineup

We compare three scenarios for the exact same **complex** task prompt:

1. **Simple prompt**: a short system instruction + user task
2. **With skills.md**: the system prompt includes a skills file
3. **With agents + tools**: the system prompt includes agent guidance and tool schemas

The goal is to keep the task identical and only change the instruction layer so the comparison is fair.

## The task (full text)

```text
You are the lead engineer preparing a migration and launch plan for a multi-tenant SaaS. Write a structured response with:
- A 3-phase plan (discovery, migration, stabilization) with owners and timelines.
- A risk register with impact/likelihood, mitigation, and rollback triggers.
- A QA strategy including load testing, data validation, and monitoring SLOs.
- A communication plan for internal teams and customers.
- Success metrics and a go/no-go checklist.
Keep it concise but specific.
```

We measure:
- Prompt tokens
- Reserved tokens (output budget)
- Total tokens (prompt + reserved)
- Remaining tokens in the context window
- A simple estimated latency (linear with total tokens)
- A live API run with real response time and usage tokens

## Code widget: run the comparison

```bash
python analysis/compare_contexts.py --skills-file analysis/SKILLS.md --agents-file analysis/AGENTS.md --tools-file analysis/tools.json --task-file analysis/task_complex.txt
```

The script writes:
- `analysis/out/context_comparison.json`
- `analysis/out/context_comparison.html`

## Code widget: core payload comparison

```python
simple_payload = _make_payload(
    system_text="You are a concise assistant.",
    user_text=task_text,
    model=args.model,
    context_window=args.context_window,
    reserved_tokens=args.reserved_tokens,
)
skills_payload = _make_payload(
    system_text="You are a concise assistant.\n\n" + skills_text,
    user_text=task_text,
    model=args.model,
    context_window=args.context_window,
    reserved_tokens=args.reserved_tokens,
)
agents_tools_payload = _make_payload(
    system_text="You are a concise assistant.\n\n" + agents_text,
    user_text=task_text,
    model=args.model,
    context_window=args.context_window,
    tools=tools,
    reserved_tokens=args.reserved_tokens,
)
```

## Results (latest run)

These numbers come from the real files in this repo:
- `analysis/SKILLS.md`
- `analysis/AGENTS.md`
- `analysis/tools.json`
- `analysis/task_complex.txt`

Run configuration:
- Model: `gpt-4.1`
- Context window: `128000`
- Reserved tokens: `512`
- Assumed speed: `200 tokens/sec`

| Scenario | Prompt tokens | Reserved | Total | Usage % | Remaining | Est. latency |
| --- | --- | --- | --- | --- | --- | --- |
| Simple prompt | 115 | 512 | 627 | 0.49% | 127373 | 3135 ms |
| With skills.md | 178 | 512 | 690 | 0.54% | 127310 | 3450 ms |
| With agents + tools | 325 | 512 | 837 | 0.65% | 127163 | 4185 ms |

## Live API run (OpenAI Responses API)

Because marketing is easy and measurements are hard, I also ran a **live** API call. The script captures real response time plus server-reported usage tokens.

## Code widget: live run

```bash
python analysis/openai_live_compare.py --skills-file analysis/SKILLS.md --agents-file analysis/AGENTS.md --tools-file analysis/tools.json --task-file analysis/task_complex.txt
```

The script writes:
- `analysis/out/live_comparison.json`

## Results (live run)

| Scenario | Response time | Usage input | Usage output | Usage total |
| --- | --- | --- | --- | --- |
| Simple prompt | 11384.6 ms | 126 | 512 | 638 |
| With skills.md | 13831.9 ms | 189 | 512 | 701 |
| With agents + tools | 13860.4 ms | 287 | 512 | 799 |

## So who wins the race?

### 1) **Speed winner: Simple prompt**
It is the lean sprinter. Minimal instruction overhead means fewer input tokens and faster responses. If your task is short and you do not need guardrails, this is the best latency.

### 2) **Consistency winner: Skills.md**
Skills add a small, steady overhead for a big behavioral upgrade. Think of it like a company handbook. You pay the onboarding cost once per call, but your answers stop wandering off into the wilderness.

### 3) **Reliability winner: Agents + tools**
Agents and tools are the heavyweight athlete. They show up with gear, checklists, and the ability to actually do the work. Heavier payload, more tokens, but fewer mistakes and more repeatable outcomes.

If this were a business, the simple prompt is a freelancer, skills are your team guidelines, and agents+tools are a full operations stack. The freelancer is cheapest per minute. The ops stack is more expensive but can actually ship.

## Business justification (aka: what your CFO cares about)

- **Cost control:** Every extra token is a micro-cost. Skills and tools spend more, but they also reduce rework. If you cut three rounds of back-and-forth, you usually win.
- **Throughput:** The fastest response is not always the fastest delivery. Agents and tools reduce the time humans spend fixing or re-asking.
- **Risk management:** Skills and agents are compliance for your prompts. They help keep outputs on-policy and reduce surprise mistakes.
- **Scale:** The more calls you make, the more your system benefits from shared rules. A single good `SKILLS.md` can save thousands of tokens of re-explaining in aggregate.

In other words: speed is cheap, reliability is profitable.

## Code widget: JSON output

```json
{
  "Simple prompt": {
    "prompt_tokens": 115,
    "reserved_tokens": 512,
    "total_tokens": 627
  },
  "With skills.md": {
    "prompt_tokens": 178,
    "reserved_tokens": 512,
    "total_tokens": 690
  },
  "With agents + tools": {
    "prompt_tokens": 325,
    "reserved_tokens": 512,
    "total_tokens": 837
  }
}
```

## Final takeaway

The context window is a budget. Skills and agents are not “free.” They are investments. Simple prompts win the sprint, but skills and tools win the project.

If you want the fastest possible answer, keep it lean. If you want the best possible outcome at scale, pay the instruction tax and collect the reliability dividend.
