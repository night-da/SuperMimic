export async function loadMotionIndex(fetchIndex = fetch) {
  const response = await fetchIndex("data/index.json");
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`Could not load the demo index (HTTP ${response.status})`);
  const index = await response.json();
  if (!Array.isArray(index.motions)) throw new Error("Invalid demo index");
  return index.motions.length > 0 ? index : null;
}
