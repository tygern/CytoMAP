function folder = updated_copy(original)
    % A temporary copy that newer versions of MATLAB can run. 1:size(x) used to mean 1:size(x, 1),
    % and is now an error. Nothing else is changed.
    folder = tempname;
    copyfile(original, folder);
    found = dir(fullfile(folder, '**', '*.m'));
    for i = 1:numel(found)
        name = fullfile(found(i).folder, found(i).name);
        before = fileread(name);
        after = regexprep(before, '1:size\((\w+)\)', '1:size($1, 1)');
        if ~strcmp(before, after)
            file = fopen(name, 'w'); fwrite(file, after); fclose(file);
        end
    end
end
