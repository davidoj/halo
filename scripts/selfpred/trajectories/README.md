# Agent trajectories for the Halo submission

The competition judges some tracks, including "best project overall", on how we worked with coding agents. Each
of us adds our own session logs to one public Hugging Face dataset:

**https://huggingface.co/datasets/EleutherAI/selfpred-trajectories**

`competition/submission.yaml` already lists that address in `trajectories`. You add one file, `<your-name>.tar.gz`,
to the dataset. You do not need to change the git repo.

**Deadline:** upload before the cutoff, Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC; Dec 14, 6:59 PM in Sydney).
The rules say that nothing may be pushed to GitHub or Hugging Face after the cutoff.

## Steps

Run these on the machine where your agent sessions are saved.

1. Get the packing script, which this folder holds. Any checkout of the `selfpred` branch works:

   ```bash
   git clone -b ft-hf-selfpred https://github.com/davidoj/halo /tmp/halo-selfpred
   ```

2. Find your sessions for this project. Send only those, not your other projects.

   | Agent | Where its sessions are |
   |---|---|
   | Claude Code (CLI, IDE, desktop app) | `~/.claude/projects/<project-path>/`, for example `-Users-you-selfpred` for `/Users/you/selfpred`. Each session is a `<id>.jsonl` file. A folder with the same `<id>` holds its subagents: include it too. |
   | Codex CLI | `~/.codex/sessions/YYYY/MM/DD/*.jsonl`. The first line of each file names the folder it ran in. |
   | Gemini CLI | `~/.gemini/tmp/<project-hash>/chats/` |
   | Antigravity | Look in `~/.gemini/antigravity/`. If you cannot export readable sessions, see "If you cannot export" below. |

   To list your Claude Code sessions with their first prompt:

   ```bash
   cd ~/.claude/projects/<project-path> && for f in *.jsonl; do echo "$f $(grep -m1 -o '"content":"[^"]\{0,80\}' "$f")"; done
   ```

3. Optional: put the values of your own keys in a private file, one per line. The script removes these exact
   strings too. It already removes common key formats (Anthropic, OpenAI, OpenRouter, Hugging Face, GitHub, AWS,
   Modal, Backblaze, Google and private keys). For example:

   ```bash
   umask 077; { cat ~/.cache/huggingface/token; echo; gh auth token; } > /tmp/my-secrets.txt
   ```

4. Pack the sessions. Give the session files and folders as arguments:

   ```bash
   python3 /tmp/halo-selfpred/scripts/selfpred/trajectories/pack_trajectories.py --name quentin \
     --redact-file /tmp/my-secrets.txt \
     ~/.claude/projects/<project-path>/<id>.jsonl ~/.claude/projects/<project-path>/<id>
   ```

   The script works on a copy, so your original sessions do not change. By default it keeps only the
   conversation: your prompts, the agent's replies, subagent prompts and reports, and each tool call's name and
   one-line description. It leaves out tool inputs (commands, file contents, paths), tool outputs, saved tool
   output files, attachments and thinking. This mode reads Claude Code and Codex sessions. For any other
   format, the script stops; ask in the team chat before you use `--full`, which keeps everything.

   In the text that it keeps, it also:
   - removes known key formats, tokens in URLs, and the exact values in `--redact-file`;
   - removes your private notes wherever they appear: every line of `~/.agents/personal.md`,
     `~/.agents/machine.md`, `~/.claude/CLAUDE.md` and `~/.codex/AGENTS.md`. Add other notes files with
     `--private-file PATH`, for example a `CLAUDE.local.md`;
   - scans the result again, and runs `trufflehog`. It stops if either finds anything. Install trufflehog
     first with `brew install trufflehog`. Without it, the script refuses to run unless you pass
     `--skip-trufflehog`;
   - writes `quentin.tar.gz` in the current folder, and lists the files that it left out.

   Two more options:
   - `--before 2026-12-14T07:59:00Z` cuts each session at its first record from that time on, and drops every
     line after it. It also leaves out other files (tool output) written from that time on.
   - `--redact-pattern REGEX` removes text that matches a regular expression. Repeat it as needed. Use it for
     what step 5 finds, for example `--redact-pattern 'my-private-repo|my-street-name'`.

5. Look through the archive before you upload it. The conversation itself can still name a private project,
   a person or a place, or quote something that a tool printed. The script cannot know what you consider
   private, and it misses keys split across strings or encoded twice. Search for words that you would not want public,
   then pack again with `--redact-pattern`:

   ```bash
   mkdir /tmp/check && tar -xzf quentin.tar.gz -C /tmp/check && grep -r -i -c -E 'word1|word2' /tmp/check | grep -v ':0'
   ```

6. Upload it. You need write access to the EleutherAI organization on Hugging Face:

   ```bash
   hf upload EleutherAI/selfpred-trajectories quentin.tar.gz quentin.tar.gz --repo-type dataset
   ```

   With an older `huggingface_hub`, use `huggingface-cli upload` with the same arguments.

## If you cannot export

The rules accept a submission without trajectories if we say why. Tell whoever makes the final commit to the
manifest. That person adds one sentence to `notes` in `competition/submission.yaml`, for example "Sid's
Antigravity sessions could not be exported: <reason>."
