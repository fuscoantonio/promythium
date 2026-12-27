import { createContext, useContext } from "react";
import type { Route } from "./route";
import { hrefOf } from "./route";

/* Cross-screen navigation: `<Link to={{screen, ...}}>`. A real <a href> so
   middle-click and copy-link work; plain left-click goes through `go` so it
   stays a pushState, not a reload. */

type Nav = { route: Route; go: (patch: Partial<Route>, replace?: boolean) => void };

const NavContext = createContext<Nav | null>(null);
export const NavProvider = NavContext.Provider;

export function useNav(): Nav {
  const nav = useContext(NavContext);
  if (!nav) throw new Error("useNav outside <NavProvider>");
  return nav;
}

export function Link({ to, className, title, children }: {
  to: Partial<Route>;
  className?: string;
  title?: string;
  children: React.ReactNode;
}) {
  const { route, go } = useNav();
  return (
    <a className={className} title={title} href={hrefOf(route, to)}
       onClick={(e) => {
         /* Links sit inside clickable rows; the row must not also fire, even
            on a modified click. */
         e.stopPropagation();
         if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
         e.preventDefault();
         go(to);
       }}>
      {children}
    </a>
  );
}
