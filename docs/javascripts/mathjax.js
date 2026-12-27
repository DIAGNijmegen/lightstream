window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
  },
  options: {
    ignoreHtmlClass: "[\\s\\S]*",
    processHtmlClass: "arithmatex",
  },
};

document$.subscribe(() => {
  // The initial load typesets the page once MathJax is ready.
  if (typeof window.MathJax.typesetPromise === "function") {
    MathJax.typesetClear();
    MathJax.texReset();
    MathJax.typesetPromise();
  }
});
