// Chat prompt ids - mirrors training/v7/chat_format_v7.build_prompt EXACTLY (checked by tools/onnx_chat/test_prompt.mjs).
// <BOS> [<|system|> sys <|end|>] (<|user|> q <|end|> <|assistant|> a <|end|>)* <|user|> q <|end|> <|assistant|>
(function (root) {
  "use strict";
  const BOS = 2, SYSTEM = 7, USER = 8, ASSISTANT = 9, END = 10;

  // turns: [{role:'user'|'assistant', text}], alternating, ending with a user turn.
  function buildPrompt(tok, system, turns, maxPromptTokens) {
    const head = [BOS];
    if (system) head.push(SYSTEM, ...tok.encode(system.trim()), END);
    const last = turns[turns.length - 1];
    if (!last || last.role !== "user") throw new Error("conversation must end with a user turn");
    const fresh = [USER, ...tok.encode(last.text.trim()), END, ASSISTANT];
    const history = turns.slice(0, -1);
    const pairs = [];
    for (let i = 0; i + 1 < history.length; i += 2) {
      pairs.push([USER, ...tok.encode(history[i].text.trim()), END,
                  ASSISTANT, ...tok.encode(history[i + 1].text.trim()), END]);
    }
    let dropped = 0;
    let total = head.length + fresh.length + pairs.reduce((s, p) => s + p.length, 0);
    while (pairs.length && total > maxPromptTokens) {
      total -= pairs.shift().length;
      dropped++;
    }
    let ids = head.concat(...pairs, fresh);
    if (ids.length > maxPromptTokens) ids = ids.slice(ids.length - maxPromptTokens);
    return { ids, droppedTurns: dropped };
  }

  const api = { buildPrompt };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ZxPrompt = api;
})(typeof self !== "undefined" ? self : this);
