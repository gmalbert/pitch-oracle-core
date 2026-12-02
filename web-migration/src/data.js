const requests = new Map();

export function readJson(url) {
  if (!requests.has(url)) {
    const request = fetch(url).then((response) => {
      if (!response.ok || !response.headers.get("content-type")?.includes("application/json")) {
        throw new Error("The latest site data could not be loaded.");
      }
      return response.json();
    }).catch((error) => {
      requests.delete(url);
      throw error;
    });
    requests.set(url, request);
  }
  return requests.get(url);
}
