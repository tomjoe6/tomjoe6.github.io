(() => {
  const nav = document.querySelector(".site-nav");
  if (!nav) return;
  const siteVersion = "20260809-6";

  const pageFromLink = (link) => {
    const file = new URL(link.href, window.location.href).pathname.split("/").pop().toLowerCase();
    if (file === "blog.html") return "blog";
    if (file === "photography.html") return "photography";
    return "home";
  };

  let navigating = false;

  nav.addEventListener("click", (event) => {
    const link = event.target.closest("a");
    if (!link || navigating || event.defaultPrevented) return;
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;

    const destination = new URL(link.href, window.location.href);
    const current = new URL(window.location.href);
    if (destination.origin !== current.origin) return;

    const sameDocument = destination.pathname === current.pathname;
    if (sameDocument) {
      event.preventDefault();
      return;
    }

    destination.searchParams.set("sitev", siteVersion);

    const targetPage = pageFromLink(link);
    const currentPage = document.body.dataset.page || "home";
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (targetPage === currentPage || reduceMotion) {
      event.preventDefault();
      window.location.assign(destination.href);
      return;
    }

    event.preventDefault();
    navigating = true;
    document.documentElement.dataset.navTarget = targetPage;

    let completed = false;
    const finish = () => {
      if (completed) return;
      completed = true;
      nav.removeEventListener("transitionend", onTransitionEnd);
      window.location.assign(destination.href);
    };
    const onTransitionEnd = (transitionEvent) => {
      if (
        transitionEvent.target === nav &&
        transitionEvent.pseudoElement === "::before" &&
        transitionEvent.propertyName === "transform"
      ) finish();
    };

    nav.addEventListener("transitionend", onTransitionEnd);
    window.setTimeout(finish, 280);
  });

  // Minimal auto-generated BibTeX citation block at the bottom of blog articles
  const articles = document.querySelectorAll("article.article");
  if (articles.length) {
    const months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
    const file = (window.location.pathname.split("/").pop() || "index.html").replace(/\?.*$/, "");
    const slug = file.replace(/\.html$/i, "").replace(/[^a-z0-9]+/gi, "").toLowerCase() || "post";
    const canonicalUrl = `https://tomjoe6.github.io/${file}`;

    articles.forEach((article) => {
      if (article.querySelector(".cite-block")) return;
      const h1 = article.querySelector("h1");
      if (!h1) return;

      const lang = article.dataset.langContent === "zh" ? "zh" : "en";
      const title = h1.textContent.trim().replace(/\s+/g, " ");
      const metaText = article.querySelector(".article-meta")?.textContent || "";
      const dateMatch = metaText.match(/(\d{4})-(\d{2})-(\d{2})/);
      const year = dateMatch ? dateMatch[1] : String(new Date().getFullYear());
      const month = dateMatch ? months[Math.max(0, Math.min(11, Number(dateMatch[2]) - 1))] : "";
      const key = `cui${year}${slug}`;

      const lines = [
        `@misc{${key},`,
        `  author       = {Cui, Juntong},`,
        `  title        = {${title}},`,
        `  year         = {${year}},`,
      ];
      if (month) lines.push(`  month        = {${month}},`);
      lines.push(`  howpublished = {\\url{${canonicalUrl}}}`);
      lines.push(`}`);
      const bibtex = lines.join("\n");

      const section = document.createElement("section");
      section.className = "cite-block";

      const head = document.createElement("div");
      head.className = "cite-head";

      const heading = document.createElement("h2");
      heading.className = "cite-title";
      heading.textContent = lang === "zh" ? "引用本文" : "Citation";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cite-copy";
      const labelIdle = lang === "zh" ? "复制 BibTeX" : "Copy BibTeX";
      const labelDone = lang === "zh" ? "已复制" : "Copied";
      btn.textContent = labelIdle;
      btn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(bibtex);
        } catch {
          const ta = document.createElement("textarea");
          ta.value = bibtex;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          ta.remove();
        }
        btn.textContent = labelDone;
        btn.classList.add("is-copied");
        window.setTimeout(() => {
          btn.textContent = labelIdle;
          btn.classList.remove("is-copied");
        }, 1600);
      });

      const pre = document.createElement("pre");
      pre.className = "cite-code";
      const code = document.createElement("code");
      code.textContent = bibtex;
      pre.appendChild(code);

      head.append(heading, btn);
      section.append(head, pre);
      article.appendChild(section);
    });
  }
})();
