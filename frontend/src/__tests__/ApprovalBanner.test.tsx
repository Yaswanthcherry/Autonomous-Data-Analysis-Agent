import "@testing-library/jest-dom";
import { render, screen, fireEvent } from "@testing-library/react";
import { ApprovalBanner } from "@/components/ApprovalBanner";

describe("ApprovalBanner", () => {
  const proposedAction = {
    action_type: "drop_columns",
    risk_level: "high",
    description: "Drop column(s) ['Cabin'] on a new versioned copy of the dataset.",
    target_columns: ["Cabin"],
    affected_rows_estimate: 891,
    creates_versioned_copy: true,
  };

  it("renders proposed action details and versioned copy badge", () => {
    render(
      <ApprovalBanner
        threadId="user:u1:session:job-1"
        proposedAction={proposedAction}
        onApprove={jest.fn()}
        onReject={jest.fn()}
      />
    );

    expect(screen.getByText("Human Approval Required")).toBeInTheDocument();
    expect(screen.getByText("drop_columns")).toBeInTheDocument();
    expect(screen.getAllByText(/Cabin/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/original preserved/i)).toBeInTheDocument();
  });

  it("calls onApprove and onReject when buttons are clicked", () => {
    const onApprove = jest.fn();
    const onReject = jest.fn();

    render(
      <ApprovalBanner
        threadId="user:u1:session:job-1"
        proposedAction={proposedAction}
        onApprove={onApprove}
        onReject={onReject}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /Approve/i }));
    expect(onApprove).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /Reject/i }));
    expect(onReject).toHaveBeenCalledTimes(1);
  });
});
