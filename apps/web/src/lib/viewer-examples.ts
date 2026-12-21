/** Tested synthetic examples for the Phase 03 question form. */

export const KNOWN_EXAMPLE_QUESTION = "When did Starlight Hill Observatory open?";

export const ABSTENTION_EXAMPLE_QUESTION = "Who narrated Glacier Chronicles?";

export const EXAMPLE_QUESTIONS = [
  {
    label: "Answered example",
    question: KNOWN_EXAMPLE_QUESTION,
  },
  {
    label: "Abstention example",
    question: ABSTENTION_EXAMPLE_QUESTION,
  },
] as const;
