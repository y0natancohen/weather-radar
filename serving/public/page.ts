export function renderPage(asset: Response, owner: boolean): Response {
  const page = new Response(asset.body, asset);
  page.headers.set("Cache-Control", "private, no-store");
  page.headers.append("Vary", "Cookie");
  page.headers.delete("ETag");
  page.headers.delete("Last-Modified");
  page.headers.delete("Content-Length");
  if (!page.ok) return page;
  if (owner) {
    return new HTMLRewriter().on("body", {element: el => el.setAttribute("data-owner", "")}).transform(page);
  }

  return new HTMLRewriter()
    .on("[data-owner-only]", {element: el => el.remove()})
    .on(".mast a[href='/replay']", {element(el) {
      el.setAttribute("href", "/owner");
      el.setInnerContent("Owner access");
    }})
    .on(".locations", {element: el => el.setAttribute("aria-label", "Forecast location")})
    .on("#home-label", {element: el => el.setInnerContent("Tel Aviv")})
    .on("body", {element: el => el.setAttribute("data-city", "")})
    .transform(page);
}
