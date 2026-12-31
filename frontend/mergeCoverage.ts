/**
 * Combine the coverage of sharded Jest runs, write Jest's usual reports to coverage/, and enforce
 * the global thresholds in jest.config.ts, which a single shard cannot meet.
 *
 * Usage: node mergeCoverage.ts <shard count> <folder with one subfolder of coverage per shard>
 */
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import process from "node:process";

import libCoverage from "istanbul-lib-coverage";
import libReport from "istanbul-lib-report";
import reports from "istanbul-reports";

import jestConfig from "./jest.config.ts";

const [shardCount, shardFolder] = process.argv.slice(2);
if (!shardCount || !shardFolder) {
  throw new Error("Usage: node mergeCoverage.ts <shard count> <folder>");
}

const shards = readdirSync(shardFolder);
if (shards.length !== Number(shardCount)) {
  throw new Error(`Expected coverage from ${shardCount} shards; found ${shards.length}.`);
}

const coverageMap = libCoverage.createCoverageMap();
for (const shard of shards) {
  coverageMap.merge(JSON.parse(readFileSync(path.join(shardFolder, shard, "coverage-final.json"), "utf8")));
}

const context = libReport.createContext({ dir: "coverage", coverageMap });
for (const reporter of ["json", "lcov", "text", "clover"] as const) {
  reports.create(reporter).execute(context);
}

const { global: thresholds, ...otherThresholds } = jestConfig.coverageThreshold ?? {};
if (!thresholds || Object.keys(otherThresholds).length > 0) {
  throw new Error("mergeCoverage.ts enforces only the global coverageThreshold.");
}
const summary = coverageMap.getCoverageSummary();
for (const metric of ["branches", "functions", "lines", "statements"] as const) {
  const threshold = thresholds[metric] ?? 0;
  const actual = summary[metric].pct;
  if (actual < threshold) {
    console.error(`Coverage for ${metric} (${actual}%) does not meet the global threshold (${threshold}%).`);
    process.exitCode = 1;
  }
}
