import React from "react";
import { createRoot } from "react-dom/client";
import { studioBuild } from "../shared/build";
import { App } from "./App";
import "@xyflow/react/dist/style.css";
import "./style.css";

export function mountWorkbench(container: HTMLElement) {
  document.documentElement.dataset.studioBuild = studioBuild;
  document.documentElement.dataset.assetCategories = "usage-v1";
  container.replaceChildren();
  createRoot(container).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>,
  );
}
