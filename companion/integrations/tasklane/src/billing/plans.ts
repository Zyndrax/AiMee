export type Tier = "free" | "pro" | "team";

export interface PlanLimits {
  label: string;
  priceHint: string;
  activeProjects: number;
  openTasks: number;
  standups: number;
  recurringTasks: boolean;
  dailyDigest: boolean;
  serverDigest: boolean;
  csvExport: boolean;
  hostedAiPerMonth: number;
  mcpCallsPerDay: number;
  activityRetentionDays: number;
}

/** The product, in one table. Change a number here to change the tiers. */
export const PLANS: Record<Tier, PlanLimits> = {
  free: {
    label: "Free", priceHint: "$0",
    activeProjects: 3, openTasks: 150, standups: 1,
    recurringTasks: false, dailyDigest: false, serverDigest: false, csvExport: false,
    hostedAiPerMonth: 0, mcpCallsPerDay: 100, activityRetentionDays: 30,
  },
  pro: {
    label: "Pro", priceHint: "$5 / month per server",
    activeProjects: Infinity, openTasks: 5_000, standups: 10,
    recurringTasks: true, dailyDigest: true, serverDigest: true, csvExport: true,
    hostedAiPerMonth: 200, mcpCallsPerDay: 2_000, activityRetentionDays: 365,
  },
  team: {
    label: "Team", priceHint: "$12 / month per server",
    activeProjects: Infinity, openTasks: 25_000, standups: Infinity,
    recurringTasks: true, dailyDigest: true, serverDigest: true, csvExport: true,
    hostedAiPerMonth: 1_000, mcpCallsPerDay: 10_000, activityRetentionDays: 730,
  },
};

export const TIER_RANK: Record<Tier, number> = { free: 0, pro: 1, team: 2 };
