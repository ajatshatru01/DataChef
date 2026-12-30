import { matchPath, useLocation, useNavigate } from "react-router";
import type { PageRoute } from "../types/datachef";

export const routes = {
  ingestion: "/",
  investigate: "/investigate",
  discovery: "/discovery",
  audit: "/audit",
} satisfies Record<PageRoute, string>;

export function useNavigation() {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const route = (Object.keys(routes) as PageRoute[]).find(key => matchPath(routes[key], pathname));
  return { route, setRoute: (next: PageRoute) => navigate(routes[next]) };
}
