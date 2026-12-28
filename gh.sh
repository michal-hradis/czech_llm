# GitHub mutation endpoints require database IDs, not issue numbers.
declare -A ids
for n in "$parent" "${children[@]}"; do
    ids[$n]=$(api "$(issue_path "$n")" --jq '.id')
    [[ ${ids[$n]} =~ ^[0-9]+$ ]] || {
        echo "Could not resolve the database ID for #$n." >&2
        exit 1
    }
done

echo "Linking sub-issues to #$parent..."
sub_path="$(issue_path "$parent")/sub_issues"
existing=$(api --paginate "$sub_path" --jq '.[].number')
for child in "${children[@]}"; do
    if contains_number "$existing" "$child"; then
        echo "  #$child is already a sub-issue of #$parent"
    else
        # Do not replace an existing, different parent.
        api --method POST "$sub_path" -F "sub_issue_id=${ids[$child]}" >/dev/null
        echo "  Added #$child as a sub-issue of #$parent"
    fi
done

echo "Linking blocked-by dependencies..."
for row in "${dependencies[@]}"; do
    read -r -a numbers <<< "$row"
    blocked=${numbers[0]}
    dependency_path="$(issue_path "$blocked")/dependencies/blocked_by"
    existing=$(api --paginate "$dependency_path" --jq '.[].number')
    for prerequisite in "${numbers[@]:1}"; do
        if contains_number "$existing" "$prerequisite"; then
            echo "  #$blocked is already blocked by #$prerequisite"
        else
            api --method POST "$dependency_path" -F "issue_id=${ids[$prerequisite]}" >/dev/null
            echo "  Added: #$blocked is blocked by #$prerequisite"
        fi
    done
done

# Verify that every requested relationship exists after the writes.
echo "Verifying native relationships..."
existing=$(api --paginate "$sub_path" --jq '.[].number')
for child in "${children[@]}"; do
    contains_number "$existing" "$child" || {
        echo "Verification failed: missing sub-issue #$child." >&2
        exit 1
    }
done
for row in "${dependencies[@]}"; do
    read -r -a numbers <<< "$row"
    blocked=${numbers[0]}
    existing=$(api --paginate "$(issue_path "$blocked")/dependencies/blocked_by" --jq '.[].number')
    for prerequisite in "${numbers[@]:1}"; do
        contains_number "$existing" "$prerequisite" || {
            echo "Verification failed: #$blocked not blocked by #$prerequisite." >&2
            exit 1
        }
    done
done
echo "Verified: 8 sub-issues and 10 blocked-by dependencies."
echo "https://github.com/$repo/issues/$parent"
