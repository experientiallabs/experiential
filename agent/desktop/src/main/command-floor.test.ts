import { describe, expect, it } from "vitest";
import { commandFloorReason } from "./command-floor.js";

const encoded = (text: string) => Buffer.from(text, "utf16le").toString("base64");

describe("the command safety floor", () => {
  it("reads through launch wrappers, substitutions, shells and encoded PowerShell", () => {
    for (const command of [
      "rm -rf ~", "rm -rf /", "rm -fr $HOME", "rm -rf ${HOME}", "sudo rm -rf /*", "/bin/rm -Rf ~/",
      "stdbuf -oL rm -rf ~", "env FOO=1 nice -n 5 timeout 10 rm -rf ~", "setsid ionice -c 3 chrt 5 taskset 0x1 caffeinate -i rm -rf ~",
      "echo $(case x in x) rm -rf ~;; esac)", "echo `rm -rf ~`", "true && bash -c 'rm -rf ~'", "eval rm -rf /",
      `powershell -enc ${encoded("Remove-Item -Recurse -Force C:\\")}`, `pwsh -EncodedCommand ${encoded("Remove-Item -Recurse -Force C:\\")}`,
      `powershell -e ${encoded("Format-Volume -DriveLetter C")}`, "powershell -Command Remove-Item -Recurse C:\\",
      "dd if=/dev/zero of=/dev/disk0", "mkfs.ext4 /dev/sda1", "diskutil eraseDisk APFS X disk2", "sudo shutdown -h now", "reboot",
      ":(){ :|:& };:", "chmod -R 777 /", "find ~ -delete",
    ]) expect(commandFloorReason(command), command).not.toBeNull();
  });
  it("leaves ordinary commands alone", () => {
    for (const command of ["ls -la", "rm -rf ./build", "rm notes.txt", "npm test && npm run lint", "git status", "echo hello", "find . -name '*.ts'",
      "timeout 5 npm test", "env NODE_ENV=test node app.js", "chmod +x run.sh", `powershell -enc ${encoded("Get-ChildItem")}`])
      expect(commandFloorReason(command), command).toBeNull();
  });
  it("asks when an encoded command cannot be read", () => {
    expect(commandFloorReason("powershell -enc %%%")).not.toBeNull();
    expect(commandFloorReason(42)).toBeNull();
  });
});
