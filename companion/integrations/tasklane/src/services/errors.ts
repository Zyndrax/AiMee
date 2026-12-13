/** An error whose message is safe and useful to show to the person who caused it. */
export class UserError extends Error {
  constructor(message: string, public code: "not_found" | "forbidden" | "invalid" | "limit" = "invalid") {
    super(message);
  }
}

export const notFound = (what: string) => new UserError(`${what} not found, or you don't have access to it.`, "not_found");
export const forbidden = (msg = "You don't have permission to do that.") => new UserError(msg, "forbidden");
