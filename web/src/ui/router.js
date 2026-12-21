// @ts-check

/** @typedef {import('./store.js').Store} Store */
/** @typedef {import('./store.js').ViewId} ViewId */

/** Parse the URL hash into a view id. Empty hash maps to 'simulator'.
 *  @param {string} hash @returns {ViewId} */
export function viewFromHash(hash) {
  return hash === '#compare' ? 'compare' : 'simulator';
}

/** Map a view id to its URL hash.
 *  @param {ViewId} view @returns {string} */
export function hashForView(view) {
  return view === 'compare' ? '#compare' : '';
}

/** Wire hash routing and accessible tablist navigation to the app store.
 *  @param {Store} store
 *  @param {{
 *    tablist: HTMLElement,
 *    tabs: Record<ViewId, HTMLButtonElement>,
 *    panels: Record<ViewId, HTMLElement>,
 *  }} els
 *  @returns {() => void} */
export function initRouter(store, els) {
  /** @type {ViewId[]} */
  const order = ['simulator', 'compare'];

  /** @param {ViewId} view */
  const applyView = (view) => {
    for (const id of order) {
      const active = id === view;
      const tab = els.tabs[id];
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      els.panels[id].hidden = !active;
    }
  };

  /** @param {ViewId} view @param {boolean} [focusTab] */
  const navigate = (view, focusTab = false) => {
    const target = hashForView(view);
    if (window.location.hash !== target) {
      if (target === '') {
        window.history.pushState(null, '', window.location.pathname + window.location.search);
        store.setState({ view });
      } else {
        window.location.hash = target;
      }
    } else {
      store.setState({ view });
    }
    if (focusTab) els.tabs[view].focus();
  };

  const syncFromLocation = () => {
    store.setState({ view: viewFromHash(window.location.hash) });
  };

  /** @param {KeyboardEvent} e */
  const onKeyDown = (e) => {
    const currentIdx = order.findIndex((id) => els.tabs[id] === document.activeElement);
    if (currentIdx === -1) return;
    let nextIdx = -1;
    if (e.key === 'ArrowRight') nextIdx = (currentIdx + 1) % order.length;
    else if (e.key === 'ArrowLeft') nextIdx = (currentIdx - 1 + order.length) % order.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = order.length - 1;
    if (nextIdx === -1) return;
    e.preventDefault();
    navigate(order[nextIdx], true);
  };

  const onSimClick = () => navigate('simulator');
  const onCmpClick = () => navigate('compare');

  const unsubscribe = store.subscribe((state, prev) => {
    if (state.view !== prev.view) applyView(state.view);
  });

  els.tabs.simulator.addEventListener('click', onSimClick);
  els.tabs.compare.addEventListener('click', onCmpClick);
  els.tablist.addEventListener('keydown', onKeyDown);
  window.addEventListener('hashchange', syncFromLocation);
  window.addEventListener('popstate', syncFromLocation);

  const initialView = viewFromHash(window.location.hash);
  store.setState({ view: initialView });
  applyView(initialView);

  return () => {
    unsubscribe();
    els.tabs.simulator.removeEventListener('click', onSimClick);
    els.tabs.compare.removeEventListener('click', onCmpClick);
    els.tablist.removeEventListener('keydown', onKeyDown);
    window.removeEventListener('hashchange', syncFromLocation);
    window.removeEventListener('popstate', syncFromLocation);
  };
}
