import { launchRequest } from "./workbench-launch";
import { prefetchForWorkbenchTarget } from "./chunk-prefetch";
import { prefetchHttpBootstrap } from "./workbench-bootstrap";
import { mountWorkbench } from "./mount-workbench";

const initialTarget = launchRequest();
prefetchForWorkbenchTarget(initialTarget);
prefetchHttpBootstrap(initialTarget);
mountWorkbench(document.getElementById("root")!);
