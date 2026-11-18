from IPython.display import display, FileLink

# Keep full tables and backups on disk, not in the browser output.
for stage in STAGES:
    print(f"\n=== Stage: {stage} ===", flush=True)
    try:
        result = suite.run(stage)
        if hasattr(result, "to_csv"):
            table_path = suite.out / f"{stage}_returned_table.csv"
            result.to_csv(table_path, index=False)
            print(f"Saved {len(result)} result rows to {table_path.name}", flush=True)
    finally:
        # Also export completed work if a stage raises an error or is interrupted.
        archive = suite.export()

print("All selected stages completed. Download the output ZIP to preserve the results.")
if Path('/kaggle').exists():
    os.chdir('/kaggle/working')
    display(FileLink('10_completion_outputs.zip'))
else:
    display(FileLink(str(archive)))
