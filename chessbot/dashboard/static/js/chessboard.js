// Draws chess boards in HTML. We use them for the game, the layouts to collect and the recognized pieces

const FILES = "abcdefgh";
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
export const PIECE_LETTERS = { pawn: "p", knight: "n", bishop: "b", rook: "r", queen: "q", king: "k" };

export function pieceHtml(letter) {
  // Takes a FEN letter, uppercase for white
  const color = letter === letter.toUpperCase() ? "white" : "black";
  return `<span class="piece ${color}">${GLYPHS[letter.toLowerCase()]}︎</span>`;
}

export function parseFen(fen) {
  // Turns a FEN into {square name: FEN letter}
  const pieces = {};
  fen.split(" ")[0].split("/").forEach((row, i) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) {
        file += Number(ch);
      } else {
        pieces[FILES[file] + (8 - i)] = ch;
        file += 1;
      }
    }
  });
  return pieces;
}

export function drawBoard(element, orientation, fill, coordinates = false) {
  // Draws the board as seen by the color in orientation. fill(square, div) puts something on each square
  const ranks = orientation === "white" ? [8, 7, 6, 5, 4, 3, 2, 1] : [1, 2, 3, 4, 5, 6, 7, 8];
  const files = orientation === "white" ? FILES.split("") : FILES.split("").reverse();
  element.innerHTML = "";
  for (const rank of ranks) {
    for (const file of files) {
      const square = file + rank;
      const div = document.createElement("div");
      div.className = "square " + ((FILES.indexOf(file) + rank) % 2 === 1 ? "dark" : "light");
      if (coordinates && file === files[0]) div.innerHTML += `<span class="coord rank">${rank}</span>`;
      if (coordinates && rank === ranks[7]) div.innerHTML += `<span class="coord file">${file}</span>`;
      fill(square, div);
      element.appendChild(div);
    }
  }
}
