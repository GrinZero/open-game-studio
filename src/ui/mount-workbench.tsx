import React from "react";
import { createRoot } from "react-dom/client";
import { studioBuild } from "../shared/build";
import { App } from "./App";
import { LocaleProvider, applyLocale, resolveInitialLocale } from "./i18n";
import "@xyflow/react/dist/style.css";
import "./style.css";

export function mountWorkbench(container: HTMLElement) {
  applyLocale(resolveInitialLocale());
  document.documentElement.dataset.studioBuild = studioBuild;
  document.documentElement.dataset.assetCategories = "usage-v1";
  container.replaceChildren();
  createRoot(container).render(
    <React.StrictMode>
      <LocaleProvider>
        <App />
      </LocaleProvider>
    </React.StrictMode>,
  );
}
