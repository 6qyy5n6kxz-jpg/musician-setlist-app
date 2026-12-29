import { strToU8, zipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { chartEntriesFromZip } from "./zipImport";

describe("zip import", () => {
  it("keeps chart files from nested folders and skips macOS junk", () => {
    const zip = zipSync({
      "Library/Wonderwall.onsong": strToU8("Wonderwall\nOasis\nKey: F#m\n\nVerse 1:\n[Em]Today"),
      "Library/Jolene.chopro": strToU8("{title: Jolene}\n[Am]Jolene"),
      "Library/Charts/Piano Man.pdf": new Uint8Array([37, 80, 68, 70]),
      "__MACOSX/Library/._Jolene.chopro": strToU8("junk"),
      "Library/._Wonderwall.onsong": strToU8("junk"),
      "Library/OnSong.sqlite3": new Uint8Array([1, 2, 3]),
      "Library/notes.docx": strToU8("x"),
    });
    const names = chartEntriesFromZip(zip.buffer as ArrayBuffer).map((e) => e.name);
    expect(names).toEqual(["Jolene.chopro", "Piano Man.pdf", "Wonderwall.onsong"]);
  });
});

import { importChart as _ic, isChordDiagramLine } from "./music/convert";
describe("Ultimate Guitar app share", () => {
  it("drops chord diagram lines", () => {
    expect(isChordDiagramLine("G     3-5-5-4-3-3")).toBe(true);
    expect(isChordDiagramLine("Cm    8-10-10-8-8-8")).toBe(true);
    expect(isChordDiagramLine("Am x02210")).toBe(true);
    expect(isChordDiagramLine("G  D  Em  C")).toBe(false);
    const c = _ic("G     3-5-5-4-3-3\nB     7-9-9-8-7-7\n\n{start_of_verse: Verse 1}\nHello [G]there\n{end_of_verse}\n");
    expect(c.body).not.toContain("3-5-5");
  });
});
