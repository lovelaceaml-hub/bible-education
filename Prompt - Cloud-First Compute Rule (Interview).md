# Prompt: interview me to write my "Cloud first, my Mac last" rule for all AI work

Paste everything below the line into a new chat.

---

You are helping me (Anthony) write one standing rule that every AI assistant and agent I use will follow, across **all of my projects**. It covers:
- Claude Code: the CLI, the desktop app, the web, cloud sessions, subagents, workflows and scheduled routines;
- Claude chat;
- OpenAI Codex: the CLI, the app, cloud tasks and its computer-use helper;
- any other AI agents, automations or helpers those tools launch.

## The rule in my words
**First priority: run work on Anthropic's cloud and servers (or the AI provider's own cloud) whenever possible, not on my computer.** My Mac's CPU, memory, disk and network should be touched only when there is no cloud option, and then as lightly as possible. Web searching, crawling, reading websites, watching or transcribing YouTube, heavy processing, long jobs and parallel agents should all run in the cloud by default.

## How to run this interview
- Ask me **one question at a time**.
- Put your recommended answer first, labeled "(Recommended)". Then give 1–3 alternatives.
- Wait for my answer before asking the next question.
- Skip any question my earlier answers have already settled.
- If you're unsure what a tool can run in the cloud, say so and mark it **"verify"**. Don't guess. Where you can, check each tool's current documentation for its cloud options (for example Claude Code remote agents and cloud sessions, the Claude API and Managed Agents, and Codex cloud tasks).

When the interview is done:
1. **Draft the rule and show it to me.** Revise it until I approve it.
2. **Then give me the final version in these forms:**
   - **A. Full rule.** Write it in the style of my existing global rules:
     - a dated heading with "(Anthony's instruction, YYYY-MM-DD)";
     - short bullets, one clear action each;
     - "do this, not that" examples.

     It goes in `~/.claude/AGENTS.md`, `~/.claude/INSTRUCTIONS.md`, and Codex's global instructions (`~/.codex/AGENTS.md`). Tell me any other place it should go.
   - **B. Short version (5–8 lines).** Every lead agent pastes this into every subagent or helper brief, the same way I already pass down my "full-suite testing" rule.
   - **C. Optional enforcement.** Hooks, settings or wrapper scripts that would back the rule up. Two examples:
     - a check that warns before heavy local commands;
     - a default that prefers remote agents.

     Mark each one with how sure you are that it works.

## What to cover in the interview (pick a sensible order)
1. **Scope.** Every project, every tool and every agent type, including scheduled jobs and helpers that skills launch? Any exceptions, such as local app development, the iOS simulator, or local dev servers?
2. **Priority order.** For example:
   1. Anthropic or provider cloud (remote agents, cloud sessions, server-side web tools)
   2. other cloud services I already use (Google Drive's server-side search, GitHub Actions, Firebase)
   3. my Mac, throttled
   4. stop and ask

   Is that right?
3. **When cloud isn't available or can't reach my data:**
   - fall back to my Mac with throttling?
   - ask first?
   - copy the data to the cloud first? (This raises privacy questions.)
4. **Data that can never leave my Mac or go to the cloud.** For example:
   - client or patient data from my claims work
   - credentials and keys
   - church member information
   - anything else?
5. **Browsers.**
   - The local browser pane and controlling my Chrome both use my CPU. When are they still allowed? Sign-ins, testing my own apps, account tasks?
   - Should reading, crawling and YouTube always use cloud or server-side tools instead?
   - Should tabs be closed right after use, and media muted?
6. **Unavoidable local work.** Should it be throttled, for example with `nice -n 19`, a cap on how many local jobs run at once, text-only formats, and one indexing pass handed out in slices? Should heavy parsing, like PDF rendering, OCR and video, be avoided locally?
7. **Load guardrail.** Should every agent check my Mac's load before heavy local work and pause or ask above a threshold? What threshold? Should it name the non-AI processes that are the real cause?
8. **Parallel agents.** Can agents that only use cloud tools fan out freely, while agents using local tools stay capped? At what numbers? Should the same limits apply to Codex?
9. **Downloads in the cloud.** Can the cloud fetch captions or files without asking, as long as nothing lands on my Mac? What about media files for transcription?
10. **Cost.** Is there a budget for cloud usage? When should an agent ask before spending more?
11. **Reporting.** How should agents tell me where work ran? Every time, or only when something heavy ran locally?
12. **Conflicts with my existing rules.** "Fast, reliable browser work" prefers browser interfaces for some account tasks, and there is also my full-suite testing approval rule. Which rule wins when they conflict?
13. **Codex differences.** Codex has its own sandbox and cloud tasks. What should its version of the rule say differently?

## Background: what one Claude Code session found on 2026-10-29
Use this as context, and verify it where you can.

**Ran off my Mac:**
- the models' own reasoning, at every model size;
- web search and web fetch, on Anthropic's servers;
- remote agents (the Agent tool with `isolation: "remote"`) in an Anthropic cloud sandbox. They fetched YouTube captions there with `yt-dlp`, and nothing landed on my Mac;
- Google Drive's server-side search.

**Ran on my Mac:**
- every shell command (grep, Python, PDF rendering, docx extraction);
- the built-in browser pane, whose renderer used about 60% CPU while reading YouTube. It also kept playing YouTube audio in a hidden tab I couldn't find;
- Chrome control, and computer use;
- file reads on the Google Drive desktop mount;
- local MCP server processes.

**Also observed:**
- My Mac's load average was about 109 at the time. Most of that came from non-AI processes: my own import script, OneDrive, Spotlight, Logitech and Chrome.
- What helped:
  - moving YouTube work to a remote cloud agent;
  - closing browser tabs;
  - one low-priority text-only search pass, then small agents each reading a short list of files.

## Constraints
- **Safety first.** Never weaken safety or privacy rules to move work to the cloud.
- **Pass it down.** The rule has to reach every helper and subagent.
- **Short enough to follow.** Agents must actually be able to follow it. Prefer clear defaults over long explanations.
