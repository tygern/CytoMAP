function save_table(app, sample, found, out, name)
    % Show cell types by name, not by their internal number.
    columns = found.Properties.VariableNames;
    gates = startsWith(columns, Constants.gate_tag);
    columns(gates) = strcat('type:', cellstr(Helper.gate_tag2full(app, columns(gates), sample)));
    writecell(columns, fullfile(out, [name '.csv']));
    writematrix(table2array(found), fullfile(out, [name '.csv']), 'WriteMode', 'append');
end
