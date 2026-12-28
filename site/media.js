// The page reads as Video without this script; it adds the other media.
const media = [
  { name: "Video", title: "A three-hour recording",
    note: "Video · addresses are seconds into the file.",
    at: ["01:14:22", "01:14:22 · voice", "01:12:08 – 01:19:40 · face", "22:07 · on screen", "47:51 · frame", "01:12:08 – 01:19:40"] },
  { name: "Audio", title: "A recorded conversation",
    note: "Audio · addresses are seconds into the file. Nothing is shown, so three layers stay empty.",
    at: ["38:11", "38:11 · voice", null, null, null, "36:02 – 41:50"] },
  { name: "Documents", title: "A 40-page contract",
    note: "Documents · addresses are a page and a range of characters, so a quotation is exact. Scanned pages are read too.",
    at: [null, null, null, "p. 14 · chars 2,180–2,242", "p. 9 · page", "p. 14 · chars 2,180–2,242"] },
  { name: "Images", title: "A photographed letter",
    note: "Images · the text in the picture is read line by line, each line with its place.",
    at: [null, null, null, "line 6 · its box", "whole picture", "line 6 · quote"] },
];

const chips = document.querySelectorAll("#layers .chip");
const pills = document.getElementById("pills");

function show(medium) {
  document.getElementById("source-title").textContent = medium.title;
  document.getElementById("note").textContent = medium.note;
  chips.forEach((chip, i) => {
    chip.textContent = medium.at[i] ?? "none";
    chip.classList.toggle("empty", medium.at[i] === null);
  });
  for (const pill of pills.children) {
    pill.setAttribute("aria-pressed", String(pill.textContent === medium.name));
  }
}

for (const medium of media) {
  const pill = document.createElement("button");
  pill.type = "button";
  pill.textContent = medium.name;
  pill.addEventListener("click", () => show(medium));
  pills.append(pill);
}
show(media[0]);
