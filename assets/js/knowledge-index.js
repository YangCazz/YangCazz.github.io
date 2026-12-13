// Each posting list is exported by CazzKB's BM25Index.search(). Tokenize the
// same way in the directory and full project so both rank the same paragraphs.
export function rankPassages(query, terms) {
  const words = query.toLowerCase().match(/[a-z0-9_]+|[一-鿿]+/g) || [];
  const tokens = words.flatMap(word =>
    /[一-鿿]/.test(word) ? [...word.slice(1)].map((c, i) => word[i] + c) : [word]);
  const scores = new Map();
  for (const token of tokens) {
    if (!Object.hasOwn(terms, token)) continue;
    for (const [id, weight] of terms[token]) scores.set(id, (scores.get(id) || 0) + weight);
  }
  const order = [...scores].sort(([a, x], [b, y]) => y - x || a - b);
  return {tokens, order};
}

// The archived text extractor removed multiplication signs with Markdown emphasis.
export const readablePassage = text => text.replace(/top_k  +(?=2|candidate_multiplier)/g, 'top_k × ');

export function highlightPassage(element, paragraph, tokens) {
  // Tokens contain only letters, digits, CJK ideographs and underscores.
  const highlight = new RegExp('(' + [...new Set(tokens)].join('|') + ')', 'ig');
  readablePassage(paragraph).split(highlight).forEach((part, i) => {
    if (i % 2) {
      const mark = document.createElement('mark');
      mark.textContent = part;
      element.append(mark);
    } else {
      element.append(part);
    }
  });
}
