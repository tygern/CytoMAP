function reference(data, out, radius)
% Run the original CytoMAP on a folder of CSV files, one for each cell type, and save what it finds.
%
%   matlab -batch "cd matlab-check; reference('DATA', 'OUT', 50)"
%
% Nothing in legacy/ is changed. compare.py checks the results against the new version.
    if nargin < 3, radius = 50; end
    here = fileparts(mfilename('fullpath'));
    addpath(genpath(updated_copy(fullfile(here, '..', 'legacy', 'CytoMAP'))));
    if ~exist('interp', 'file'), addpath(fullfile(here, 'stand-ins')); end
    warning('off', 'all');
    if ~isfolder(out), mkdir(out); end
    data = [char(data) filesep];

    app = CytoMAP;
    tidy = onCleanup(@() close('all', 'force'));
    found = dir([data '*.csv']);
    files = {{found.name}};
    names = IO.get_sample_names(app, {data}, files);
    dat = IO.get_dat({data}, files, names);
    rows = IO.get_table_data(files, dat, names);
    IO.func_load_execute([], app, dat, files, {data}, names{end}, rows);
    sample = fieldnames(app.data);
    sample = sample{1};
    save_table(app, sample, app.data.(sample).AllCells, out, 'cells');
    fprintf('imported %d cells\n', height(app.data.(sample).AllCells));

    types = Helper.gate_tag2full(app, Helper.get_gate_tags(app, sample), sample);
    step('distances', @() Analysis.dist_func_backend(app, {sample}, types, 'calc_dens', true, 'dens_radius', radius));
    save_table(app, sample, app.data.(sample).AllCells, out, 'distances');

    step('raster, slow', @() Analysis.raster_scan_backend(app, {sample}, radius, true));
    save_table(app, sample, app.data.(sample).MFIRSN, out, 'raster-slow');
    step('raster, fast', @() Analysis.raster_scan_backend(app, {sample}, radius, false));
    save_table(app, sample, app.data.(sample).MFIRSN, out, 'raster-fast');
    % The original mixes up the neighbourhoods that it works out together, unless that is one at a time.
    for batch = [1, 100]
        step(sprintf('cell centred, %d at a time', batch), ...
            @() Analysis.cell_ctr_backend(app, {sample}, types(1), radius, batch));
        save_table(app, sample, app.data.(sample).MFICCN, out, sprintf('cell-%d', batch));
    end

    % Every way of normalising, on the fast scan.
    channels = Helper.get_channels(app, sample);
    channels = channels(~ismember(channels, {'X', 'Y', 'Z'}));
    ways = {
        'raw', 'Cellularity: Number of Cells / Neighborhood'
        'density', 'Density: Number of Cells / Volume (Area if 2D) Per Neighborhood'
        'composition', 'Composition: Number of Cells / Total cells in Neighborhood'
        'maximum', 'Global Composition: Number of Cells / Max Cells in Tissue Neighborhoods'
        'fold', 'Global Fold Change: Number of Cells / Mean Cells in Tissue Neighborhoods'
        'standardised', 'Standardize: subtract Mean, divide by standard deviation'
        };
    for i = 1:size(ways, 1)
        weights = ones(1, numel(types));
        more = ones(1, numel(channels));
        [values, ~, ~, ~, kept] = Helper.func_loaddata(app, {sample}, types, channels, weights, more, ...
            'Raster Scanned Neighborhoods', ways{i, 2}, 'Sample', 1, ways{i, 2});
        writematrix(values, fullfile(out, ['normalised-' ways{i, 1} '.csv']));
        if iscell(kept), kept = kept{1}; end
        writematrix(double(kept(:)), fullfile(out, ['kept-' ways{i, 1} '.csv']));
    end
    writecell([types(:); channels(:)], fullfile(out, 'normalised-names.csv'));
    disp('done');
end

function step(name, work)
    started = tic;
    work();
    fprintf('%s: %.1f s\n', name, toc(started));
end
