function [file, folder] = uigetfile(varargin)
% Chooses the file named in CYTOMAP_FILE, where a person would pick one.
    [folder, name, kind] = fileparts(getenv('CYTOMAP_FILE'));
    file = [name kind];
    folder = [folder filesep];
end
